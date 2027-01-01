# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import itertools
import math
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import pyglet
from pyglet import gl
from pyglet.math import Mat4, Vec3, Vec4
from pyglet.window import key
from wakepy import keep

from dswarm import __version__, ending, opening
from dswarm.allies import ENGINE_COLOR, AlliedView, Flash, Streak, allied_view, build_light_triangles
from dswarm.entities import SpringTrap
from dswarm.factory import CRANES, TRANSPORTERS, WORKSTATIONS
from dswarm.far_fleet import build_far_group_mesh, far_fleet_view
from dswarm.geometry import PLANET_SPHERE_CENTER, PLANET_SPHERE_RADIUS, build_tower_field
from dswarm.graphics import (
    BACKDROP_MAP_SIZE,
    CLOUD_HEIGHTS,
    CLOUD_TEX_SIZE,
    CUBE_MAP_FACES,
    GROUND_TEX_SIZE,
    OCTAHEDRON_EDGES,
    OCTAHEDRON_FACES,
    OCTAHEDRON_VERTICES,
    PUFF_TEX_SIZE,
    PYRAMID_BARRIER_EDGES,
    PYRAMID_BARRIER_FACES,
    PYRAMID_BARRIER_VERTICES,
    ROCK_TEX_SIZE,
    SPACE_ENVIRONMENT,
    FlatMeshData,
    LineMeshData,
    SolidEnvironment,
    build_basis_matrix,
    build_beam_cylinder_mesh,
    build_boss_asteroid_mesh,
    build_box_mesh,
    build_dashed_segment_positions,
    build_glow_disc,
    build_grass_mesh,
    build_holed_square,
    build_jet,
    build_lockon_circle_mesh,
    build_mars_mesh,
    build_missile_mesh,
    build_moon_floor_mesh,
    build_phobos_mesh,
    build_planet_mesh,
    build_ring_guide_mesh,
    build_rock_mesh,
    build_shadow_disc_mesh,
    build_shot_mesh,
    build_spacedust_mesh,
    build_sphere_mesh,
    build_starfield_mesh,
    build_surface_matrix,
    create_backdrop_bake_program,
    create_backdrop_program,
    create_body_program,
    create_cloud_bake_program,
    create_cloud_overlay_program,
    create_cloud_program,
    create_cloud_smooth_program,
    create_grass_bake_program,
    create_ground_program,
    create_lit_fog_program,
    create_puff_bake_program,
    create_rock_bake_program,
    create_rock_program,
    create_sand_bake_program,
    create_shadow_program,
    create_sky_program,
    create_solid_program,
    create_unlit_fog_program,
    solid_environment,
)
from dswarm.gravity_stake import build_gravity_halo, build_gravity_stake, gravity_stake_matrix, halo_level
from dswarm.input import InputManager
from dswarm.menu import ITEMS, MAX_VOLUME, PauseMenu, step_volume
from dswarm.models import (
    SolidModel,
    build_model_voxels,
    build_pillar_rows,
    build_tower_field_model,
    load_model,
    pick_triangles,
)
from dswarm.moon_city import build_moon_city
from dswarm.placement import compute_barrier_basis, compute_station_hatch_frame
from dswarm.planet import ENTRY_SPEED, ballistic_position
from dswarm.poses import (
    enemy_orientation,
    leech_placement,
    tower_part_placement,
    turret_placement,
    worn_tint,
)
from dswarm.settings import load_volume, save_volume, settings_path
from dswarm.shadows import MOON_FAR, MOON_NEAR, map_to_map, moon_shadow_focuses
from dswarm.sound import SilentSpeaker, SoundEffects, open_speaker
from dswarm.squadron import (
    DEBRIEF_TIME,
    RESPAWN_TIME,
    SQUADRON_WINGMEN,
    SquadronState,
    StageResult,
    repair_voxel_motion,
    wrap_around,
)
from dswarm.stages.moon import compute_moon_beam_geometry
from dswarm.tuning import (
    AIM_AHEAD_DIST,
    AMBUSH_WARNING_TIME,
    BALLISTIC_EXTRA_TTL,
    CROSSFIRE_BEAM_RADIUS,
    CROSSFIRE_CORE_RADIUS,
    FLEET_GUN_BEAM_RADIUS,
    LAUNCHED_BEACON_TINT,
    LEVEL_FLARE_RAD,
    LOCKON_RADIUS,
    MAX_LOCKONS,
    MAX_MISSILE_UPGRADES,
    MAX_SCORE_POPUPS,
    MISSILE_CAPACITY,
    OUTWARD_FLARE_RAD,
    PLAYER_RADIUS,
    SHAFT_SWEEP_RADIUS,
    SHELL_RADIUS,
    SIEGE_BOSS_CORE_HEIGHT,
    STAGE_ORDER,
    STATION_RADIUS,
    STATION_SPLIT_ROAD_HALF_WIDTH,
    STATION_VIS_RANGE,
    STRONGHOLD_BOSS_SHAPES,
    STRONGHOLD_OCULUS_RADIUS,
    UPGRADE_LOCKONS,
    UPGRADE_MISSILES,
)
from dswarm.world import (
    GameWorld,
    compute_outward_ship_frame,
)
from dswarm.wreck import (
    FLASH_TIME,
    PLAYER_WRECK_SEQUENCES,
    WRECK_SEQUENCES,
    WreckPart,
    WreckSequence,
    beacon_orientation,
    build_wreck_parts,
    carrier_orientation,
    mining_orientation,
    wreck_part_matrix,
)

APP_TITLE = f"d-swarm v{__version__}"

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from dswarm.cover import CoverKind, CoverPillar
    from dswarm.entities import (
        BossPod,
        BossRock,
        CrossingMeteor,
        DomeBoss,
        Enemy,
        StageId,
        StationCylinder,
        StationSplitPiece,
        StationTurret,
        StrongholdLayer,
        SupplyCarrier,
        TowerBladeLaser,
        TowerLaserStrike,
        VoxelBurst,
        Wingman,
    )
    from dswarm.geometry import Obstacle, RayHit

Movie = Literal["opening", "ending"]

FOG_COLOR = (0.02, 0.04, 0.08)
BELT_FOG_COLOR = (0.030, 0.036, 0.062)  # Dust of the asteroid belt
BELT_SWAY = 0.5  # Share of the turns of the winding course by which the dust moves on the screen; the stars take all
DUST_FINENESS = 1.7  # Grains per pixel in the middle of the screen; toward its edges, the view is stretched
BELT_DUST = 0.6  # Strength of the dust, 1 = as bright as the rocks
FLEET_FOG_COLOR = (0.040, 0.050, 0.064)  # Gray haze with a touch of blue around the alien fleet
FLEET_STARLIGHT = 0.6  # Share of the light of the stars that gets through the haze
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
HUD_MARGIN = 12  # Pixels between the left edge of the window and the meters
WINGMAN_DOT_RADIUS = 5
WINGMAN_DOT_PITCH = 14  # Pixels between the centers of the dots left of the HP bar, one dot per wingman
WINGMAN_DOT_COLOR = (218, 212, 202, 255)  # Like the hull of the wingmen
HP_BAR_X = HUD_MARGIN + SQUADRON_WINGMEN * WINGMAN_DOT_PITCH + 4
MISSILE_TICK_GAP = 2  # Pixels between the ticks of the missile meter, one tick per missile
MISSILE_GROUP = 5  # Ticks between wider gaps, which also set the missiles won by upgrades apart from the usual 20
MISSILE_GROUP_GAP = 2  # Pixels added to the gap there. With all upgrades, the ticks end below the end of the HP bar
MISSILE_COLOR = (120, 200, 255, 235)
MISSILE_LOW_COLOR = (255, 196, 70, 235)  # Not enough left for a full salvo
MISSILE_EMPTY_COLOR = (40, 46, 60, 190)
MISSILE_RELOAD_COLOR = (84, 112, 146, 215)  # The one being reloaded
RETRY_DELAY = RESPAWN_TIME
PLAYER_BREAKUP_TIME = 1.2
WINGMAN_DEPARTURE = 0.8
SPARK_TIME = 0.72
FAST_BLINK_TIME = 0.8
FOG_NEAR = 28.0
FOG_FAR = 260.0
PLANET_FOG_FAR = 800.0
ROOM_FOG_FAR = 320.0
# The shaft of the stronghold is dark, but for a faint blue light from its bottom, like that of Cherenkov radiation
SHAFT_FOG_COLOR = (0.002, 0.003, 0.007)
SHAFT_DARK_HEIGHTS = (0.0, 38.0)  # The camera is all in the dark below the first one
SHAFT_WALL_SHADE = 0.014
ROW_AIM_LAMP = 4.0  # Of the guns that have the player in their sight
SHAFT_LAMP = 26.0  # Makes up for part of the shade
SHAFT_GUIDE = 0.5  # Visibility of the guide lines on its wall, which would stand out in the dark
SHAFT_LIGHT = (0.05, 0.62, 1.70)
SHAFT_SHIMMER = 0.85
# During the fight, the light on the walls is fainter than in the ending, so that its webs do not distract
SHAFT_FIGHT_LIGHT = 0.45
SHAFT_FIGHT_SHIMMER = 0.7
SHAFT_LIGHT_TOP = 36.0  # Height that the light just reaches
SHAFT_GLOW_COLOR = (0.04, 0.38, 0.80)
# Height, brightness, and radius relative to the shaft. The lowest one reaches behind the wall, so that its rim is lit
SHAFT_GLOW_LAYERS = ((0.0, 0.28, 1.8), (14.0, 0.07, 1.0), (30.0, 0.05, 1.0), (50.0, 0.04, 1.0), (74.0, 0.03, 1.0))
# The second room of the stronghold is lit by little but its channels of energy
VAULT_FOG_COLOR = (0.016, 0.006, 0.006)
VAULT_HEIGHTS = (84.0, 108.0)  # Of the camera: the light of the first room fades between them
VAULT_SHADE = 0.06
VAULT_LAMP = 15.0  # Makes up for the shade
VAULT_COLUMN_SHADE = 0.40
VAULT_LIGHT = (2.5, 0.60, 0.07)
ROOM_FILL = 0.3  # On the walls of the dark rooms, whose sheen would give away a light at the camera
BOSS_GLOSS = 1.0  # Of the shells of the bosses in the stronghold, which mirror the lights of their rooms
BOSS_FILL = 0.6  # Strength of the plain light on them in the dark rooms
POLISHED_SHAPES = (*STRONGHOLD_BOSS_SHAPES, "boss_pod")
DEEP_SUN = 0.55  # Strength of the light from above on ships and enemies in the second and third room
PLANET_FOG_CLIMB = (6.0, 0.002)  # The view reaches further by these times the altitude and its square
PLANET_ORBIT_ALTITUDES = (300.0, 1300.0)  # Between them, the view from orbit turns into that of the plains
TOWER_FIELD_ALTITUDES = (110.0, 330.0)  # Of the camera: the towers all around the shaft fade out between them
TOWER_FIELD_FOOT = -65.0  # Below the ground everywhere
PLANET_GRASS_ALTITUDE = 120.0  # Tufts stand along the route below it
PLANET_FOG_MAX = 1.0
PLANET_GUIDE_FAR = 480.0  # The guide lines on the ground are gone at this distance
OBJECT_FOG_MAX = 0.90
METEOR_NEAR_ALPHA = 0.26  # Opacity of what of a meteor is on the camera side of the player's plane
LIGHT_DIR = (0.45, 0.82, 0.35)
SUN_COLOR = (3.6, 3.35, 3.0)
STAGE_TITLES: dict[StageId, str] = {
    "space": "BORDERLINE",
    "asteroid": "ASTEROIDS",
    "moon": "MOON",
    "fleet": "FLEET",
    "planet": "DAWN",
    "stronghold": "STRONGHOLD",
}
SHADOW_UNIT = 5  # Texture unit that nothing else uses
FAR_SHADOW_UNIT = 7
CLOUD_UNIT = 9  # Seamless tile of cloud, baked once at startup
PUFF_UNIT = 10  # Seamless block of the puffs of the clouds, baked once at startup
CLOUD_IMAGE_UNITS = (11, 12)  # Image of the clouds in the current frame, and their distance
SMOOTH_CLOUD_UNITS = (13, 14)  # The same without the traces of the steps in which it is calculated
CLOUD_COARSENESS = 2  # Pixels of the screen per pixel of that image, along and across
ENDING_CLOUD_ROWS = 720  # The ending has time for more detail: as sharp as the screen, up to this height of the image
SAND_UNIT = 15  # Seamless tiles of the plains, baked once at startup
GRASS_UNIT = 16
BACKDROP_UNIT = 8  # Noise of the dust and haze in space, baked once at startup
ROCK_TEX_UNIT = 6  # Seamless 2D regolith/crater map baked once at startup
MOON_FLOOR_TILE = 42.0
BOSS_ASTEROID_TILE = 76.0
ROCK_TILE_BASE = 1.8
ROCK_TILE_PER_RADIUS = 0.85
MOON_BUMP_STRENGTH = 0.95
MOON_SHADE_STRENGTH = 0.28
ROCK_BUMP_STRENGTH = 0.85
ROCK_SHADE_STRENGTH = 0.28
BOSS_ASTEROID_BUMP_STRENGTH = 0.90
BOSS_ASTEROID_SHADE_STRENGTH = 0.30
# Radius at the distance of Mars and color of the layers of light around the sun in the opening
SUN_GLARE = (
    (420.0, (0.95, 0.62, 0.38, 0.16)),
    (120.0, (1.0, 0.82, 0.62, 0.35)),
    (26.0, (1.0, 0.96, 0.90, 1.0)),
    (14.0, (1.0, 1.0, 1.0, 1.0)),
)
# The sun of the planet rises ahead to the left. It lights the scene from higher up and from the side, as the machines
# would otherwise be black shapes
# The sun is 7 degrees below the horizon of the plains, but in sight from orbit, where the horizon lies lower
DAWN_SUN_DIR = (-0.50, -0.122, -0.86)
DAWN_SUNLIGHT_RANGE = 0.12  # The light is at its full strength when the sun is this far above the horizon
DAWN_LIGHT_DIR = (-0.76, 0.52, -0.22)
DAWN_SUN_COLOR = (4.3, 3.1, 2.1)
DAWN_TWILIGHT_COLOR = (2.5, 2.1, 2.3)  # Light of the sky before sunrise
# Radius at the distance of the sun and color of the light that Mars is in the ending
HOME_GLARE = ((46.0, (1.0, 0.36, 0.16, 0.30)), (9.0, (1.0, 0.62, 0.42, 1.0)))
# Radius relative to the shaft and color of the blue light that breaks out of the stronghold
COLUMN_LAYERS = tuple(
    (1.3 - 0.13 * i, (0.03 + 0.05 * i, 0.32 + 0.06 * i, 0.85 + 0.02 * i, 0.07 + 0.012 * i)) for i in range(9)
)
COLUMN_FADE = 60.0  # Height over which its tip fades out
SURGE_LAYERS = 9
SURGE_STEP = 9.0
SURGE_REACH = 34.0  # The blue light brushes along the walls this far above its front
ENDING_BURN = (0.16, 0.10, 2.6)  # Radius of the exhaust, how it grows with the burn, and length
ORBIT_FILL = 0.7  # Darker than in the game, brighter than in the opening
SURGE_RADII = (62.0, 30.0)  # In the shaft and above it
SURGE_SHAFT_TOP = 36.0
TITLE_SIZE = 54
TITLE_PLACE = (0.06, 0.82)  # Shares of the window. The same in the opening and after the ending
# Columns of the result after the ending, as shares of the width: names, scores, and enemies destroyed
RESULT_COLUMNS = (0.06, 0.40, 0.58)
RESULT_TOTAL = (0.665, 24)  # Height on the screen and font size
RESULT_HEAD = (0.585, 11)
RESULT_ROW = (0.535, 15)
RESULT_ROW_STEP = 0.048
RESULT_WINGMEN = (0.215, 18)
MAX_RESULT_LINES = 7  # After a clear: enemies, squadrons, three bosses, the stage, and the total
# Columns of these lines from the center of the screen: names, points that end at the same place, and times
RESULT_LINE_COLUMNS: tuple[tuple[int, Literal["left", "right"]], ...] = ((-190, "left"), (105, "right"), (115, "left"))
RESULT_DELAY = 0.18  # From one line to the next
# Made up for the ending alone, to check how the result looks
SAMPLE_RESULTS = tuple(
    StageResult(stage, score, destroyed)
    for stage, score, destroyed in zip(
        STAGE_ORDER, (18450, 21017, 12380, 41260, 14900, 32048), (96, 88, 61, 214, 57, 143), strict=True
    )
)
MAX_DT = 0.05
PAUSE_DIMMING = 0.55  # Opacity of the black over the scene
MENU_COLOR = (150, 172, 196, 255)
MENU_SELECTED_COLOR = (120, 220, 255, 255)
VOLUME_BAR_WIDTH = 240  # In a window of 1280x720
KEY_TOGGLE_FOG = ord("1")
KEY_TOGGLE_SHADOW = ord("2")
KEY_TOGGLE_EDGES = ord("3")
MAX_WARNING_TRIANGLES = 12
MAX_DEPTH_DASHES = 120
MOVIE_RENDER_SCALES = (1.0, 0.5)
MOVIE_MEASURE_INTERVAL = 1.0
MOVIE_SLOW_FRAME_TIME = 1.0 / 45.0
MOVIE_FAST_FRAME_TIME = 1.0 / 48.0
MOVIE_FAST_WINDOWS_TO_UPSCALE = 3
CARRIER_HULL_SLICES = 6
OPENING_CULL_SAMPLES = 32
OPENING_CULL_FOV_MARGIN = 2.0
ALLIED_LIGHT_WIDTH = 0.0011  # Least half width of a distant light, relative to its distance: under a pixel
NEAR_BEAM_ALPHA = 0.26  # Of the half of a laser on the side of the camera
STRIKE_BEAM_RADIUS = 0.62
STRIKE_CORE_RADIUS = 0.22
SHAFT_SWEEP_BEAM_RADIUS = 0.95
SHAFT_SWEEP_CORE_RADIUS = 0.36
SHAFT_SWEEP_GUIDE_HEIGHT = 9.0  # Levels further above or below the player are not marked
SHAFT_SWEEP_GUIDE_WIDTH = 9.0
PIERCE_RING_RADIUS = 0.68  # Where a laser goes through the plane of the player
PIERCE_RING_COLOR = (1.0, 0.92, 0.75, 0.95)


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


def _model_bounds(model: SolidModel, indices: Sequence[int]) -> tuple[Vec3, Vec3]:
    """Return the local-space box around the vertices referenced by these triangle indices."""
    vertices = set(indices)
    xs = [model.positions[index * 3] for index in vertices]
    ys = [model.positions[index * 3 + 1] for index in vertices]
    zs = [model.positions[index * 3 + 2] for index in vertices]
    return Vec3(min(xs), min(ys), min(zs)), Vec3(max(xs), max(ys), max(zs))


def _bounds_intersect_clip(matrix: Mat4, bounds: tuple[Vec3, Vec3]) -> bool:
    """Conservatively test whether a transformed box touches the OpenGL clip volume."""
    low, high = bounds
    corners = [matrix @ Vec4(x, y, z, 1.0) for x in (low.x, high.x) for y in (low.y, high.y) for z in (low.z, high.z)]
    for axis in ("x", "y", "z"):
        values = [getattr(corner, axis) for corner in corners]
        outside_low = all(
            value < -corner.w - 0.02 * max(1.0, abs(corner.w)) for value, corner in zip(values, corners, strict=True)
        )
        outside_high = all(
            value > corner.w + 0.02 * max(1.0, abs(corner.w)) for value, corner in zip(values, corners, strict=True)
        )
        if outside_low:
            return False
        if outside_high:
            return False
    return True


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
    """Return the brightness of the lamps of a solid enemy, which flicker while it is about to ram or shoot the player."""
    if enemy.kind == "charger" and enemy.charger_state in ("hold", "lunge"):
        return 2.0 + math.sin(elapsed * 16.0 + enemy.phase)
    if enemy.kind == "crab" and enemy.crab_state == "leaping":
        return 2.0 + math.sin(elapsed * 18.0 + enemy.phase)
    if isinstance(enemy, SpringTrap) and enemy.trap_state != "folded":
        return 2.0 + math.sin(elapsed * 18.0 + enemy.enemy_id)
    if enemy.sentry_state == "parked":
        return 0.35
    if enemy.sentry_state in ("sortie", "swinging", "tailing") and enemy.fire_timer < AMBUSH_WARNING_TIME:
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


SCORE_POPUP_FONT_SIZE = 11
SCORE_POPUP_COLOR = (255, 240, 190, 190)
SCORE_POPUP_OFFSET = 14.0  # Pixels above the target
SCORE_POPUP_RISE = 22.0
BONUS_POPUP_OFFSET = 32.0  # Clear of the points of the last ship
INVULNERABLE_FLASH = 0.6  # Strength of the bright blinks after a hit
REPAIR_VOXEL_SIZE = 0.24
REPAIR_CLOUD_RADIUS = 2.7  # Distance at which the voxels of the wingman wrap the player
CARRIER_VOXELS_ACROSS = 11  # Voxels along the longest side of a destroyed supply carrier
SUPPLY_MARKER_DASHES = 14
SUPPLY_MARKER_SCALE = 1.9  # Radius of the marker relative to the enemy
SUPPLY_MARKER_MIN_ANGLE = 0.045  # Smallest radius relative to the distance from the camera
CARRIER_VOXEL_SHARE = 0.25  # Part of the voxels that is left of an enemy
SUPPLY_TINT = (0.42, 1.0, 0.70)  # Marks the voxels as helpful, unlike the red and orange enemies
UPGRADE_TINT = (0.30, 0.68, 1.25)  # Of the voxels of a spiral that improves the missiles, like its guide lines
# Enemies with a solid model of their own, and its name
SOLID_ENEMY_MODELS = {
    **{
        kind: kind
        for kind in (
            "spiral",
            "charger",
            "chain",
            "crab",
            "hatch_drone",
            "repair_bot",
            "bomber",
            "howitzer",
            "tank",
            "infantry",
            "springer",
        )
    },
    "sentry": "hatch_drone",
}
CARRIER_MODELS = {
    "fighter": "fighter",
    **SOLID_ENEMY_MODELS,
    "beacon": "beacon",
    "turret": "turret",
    "pod": "boss_pod",
}
# Balls of an explosion from the outside in: share of the radius, whiteness, and opacity
BLAST_LAYERS = ((1.0, 0.0, 0.45), (0.78, 0.35, 0.55), (0.5, 0.9, 0.9))
# Strength and reach of the fog
OBJECT_FOG = (OBJECT_FOG_MAX, FOG_FAR)
MOON_GROUND_FOG = (0.72, 440.0)
MOON_FOG_CLIMB = (30.0, 6.0)  # Height of the camera above which the fog recedes, and how far for each meter
MOON_TOWER_FOG = (0.56, 1800.0)
FLEET_FOG = (1.0, STATION_VIS_RANGE)
FLEET_GUN_SHAPES = ("turret", "small_turret", "heavy_turret")  # The other units have the fog of the enemies
MOON_GROUND_SHAPES = ("tank", "infantry", "springer")
SPRING_TRAP_VIEW = (-30.0, 260.0)  # Distances ahead of the player between which the many traps are drawn
MOON_TOWER_SHAPES = ("moon_tower", "tower_panel", "tower_pillar", "laser_cannon", "generator")
WRECK_NEAR = (2.0, 8.0)  # Distances ahead of the player between which wrecks fade in
WRECK_SHADOW_OPACITY = 0.5  # Wrecks that have faded further cast no shadow
WRECK_FLASH_SIZE = 0.28  # Kept small, where the pieces break off
WRECK_FLASH_COLOR = (2.6, 1.5, 0.6, 0.9)
FLEET_SHIP_MODELS = ("gunship", "repair_ship", "mining_ship", "carrier", "ironclad")
REPAIR_PILLAR_ROOT = 16.5  # Distance of the foot of a pillar from the axis of the repair ship, under its plates
SPLIT_NEAR_ALPHA = 0.26  # Hull pieces between the camera and the player are see-through
SOLID_GUIDE_ALPHA = 0.75  # Opaque lines would hide the white shells of distant enemies
SIEGE_ARMOR_SINK_DEPTH = 7.4  # Takes the armor of the core out of sight inside the tower of the fortress
ENERGY_TOWER_HALF_WIDTH = 2.4  # That of the model
HALL_ROOF_THICKNESS = 2.0
HALL_ROOF_HALF = 104.0  # Covers the tops of the walls too
HALL_ROOF_TINT = (0.42, 0.36, 0.40)  # In the dark outside
HALL_ROOF_LAMP = 2.4  # Its hatch is all that can be seen from there
HALL_ENTRY_DEPTH = 8.0  # Below the roof, over which the black outside gives way to the haze of the room
SHAFT_BAND_HEIGHT = 18.0  # That of the model, which repeats down the shaft


def stage_title(stage: StageId) -> str:
    """Return the number and the name of a stage in spaced letters."""
    return f"{STAGE_ORDER.index(stage) + 1:02}    /    {' '.join(STAGE_TITLES[stage])}"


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


class _ShadowMap:
    """Depth texture that is drawn into from the direction of the sun, and stays bound to a texture unit of its own."""

    def __init__(self, unit: int, size: int) -> None:
        self.unit = unit
        self.size = size
        self._texture, self._buffer = gl.GLuint(), gl.GLuint()
        gl.glGenTextures(1, self._texture)
        gl.glGenFramebuffers(1, self._buffer)
        gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._texture)
        depth = gl.GL_DEPTH_COMPONENT
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_DEPTH_COMPONENT16, size, size, 0, depth, gl.GL_FLOAT, None)
        for name, value in (
            (gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST),
            (gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST),
            (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE),
            (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE),
        ):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, name, value)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        previous = gl.GLint()
        gl.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING, previous)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._buffer)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_TEXTURE_2D, self._texture, 0)
        gl.glDrawBuffer(gl.GL_NONE)
        gl.glReadBuffer(gl.GL_NONE)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, previous.value)

    @contextmanager
    def drawing(self) -> Iterator[None]:
        """Clear the map and direct all drawing into it, then return to the framebuffer in use before."""
        framebuffer, viewport = gl.GLint(), (gl.GLint * 4)()
        gl.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING, framebuffer)
        gl.glGetIntegerv(gl.GL_VIEWPORT, viewport)
        # The map stays bound to its unit only while it is not drawn into
        gl.glActiveTexture(gl.GL_TEXTURE0 + self.unit)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._buffer)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glViewport(0, 0, self.size, self.size)
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
        yield
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, framebuffer.value)
        gl.glViewport(*viewport)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._texture)
        gl.glActiveTexture(gl.GL_TEXTURE0)

    def delete(self) -> None:
        gl.glDeleteFramebuffers(1, self._buffer)
        gl.glDeleteTextures(1, self._texture)


class _CloudImage:
    """Color and distance of the clouds in the current frame, in less detail than the screen."""

    def __init__(self, units: tuple[int, int]) -> None:
        self._units = units
        self._size = (0, 0)
        self._textures = (gl.GLuint(), gl.GLuint())
        self._buffer = gl.GLuint()
        for texture in self._textures:
            gl.glGenTextures(1, texture)
        gl.glGenFramebuffers(1, self._buffer)

    def _resize(self, size: tuple[int, int]) -> None:
        """Make the textures as large as needed, with the framebuffer bound."""
        self._size = size
        formats = ((gl.GL_RGBA16F, gl.GL_RGBA), (gl.GL_R32F, gl.GL_RED))
        for idx, (texture, unit, (stored, given)) in enumerate(zip(self._textures, self._units, formats, strict=True)):
            gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
            gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, stored, *size, 0, given, gl.GL_FLOAT, None)
            for name in (gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER):
                gl.glTexParameteri(gl.GL_TEXTURE_2D, name, gl.GL_LINEAR)
            for name in (gl.GL_TEXTURE_WRAP_S, gl.GL_TEXTURE_WRAP_T):
                gl.glTexParameteri(gl.GL_TEXTURE_2D, name, gl.GL_CLAMP_TO_EDGE)
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0 + idx, gl.GL_TEXTURE_2D, texture, 0)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glDrawBuffers(2, (gl.GLenum * 2)(gl.GL_COLOR_ATTACHMENT0, gl.GL_COLOR_ATTACHMENT0 + 1))

    @contextmanager
    def drawing(self, coarseness: float) -> Iterator[tuple[int, int]]:
        """Clear the image and direct all drawing into it, then return to the framebuffer in use before.

        Each of its pixels covers as many pixels of the screen as the coarseness, in both directions. Yield the size of the viewport of that framebuffer.
        """
        framebuffer, viewport = gl.GLint(), (gl.GLint * 4)()
        gl.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING, framebuffer)
        gl.glGetIntegerv(gl.GL_VIEWPORT, viewport)
        width, height = viewport[2], viewport[3]
        size = (max(1, int(width / coarseness)), max(1, int(height / coarseness)))
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._buffer)
        if size != self._size:
            self._resize(size)
        gl.glViewport(0, 0, *size)
        for idx in range(len(self._textures)):
            gl.glClearBufferfv(gl.GL_COLOR, idx, (gl.GLfloat * 4)())
        yield width, height
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, framebuffer.value)
        gl.glViewport(*viewport)

    def delete(self) -> None:
        gl.glDeleteFramebuffers(1, self._buffer)
        for texture in self._textures:
            gl.glDeleteTextures(1, texture)


@dataclass(frozen=True, slots=True)
class _SolidDraw:
    """One solid model to draw in a frame."""

    gpu: _GpuModel
    model: Mat4
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    lamp: float = 1.0
    guide: float = 1.0  # Visibility of its guide lines
    fill: float = 1.0  # Strength of all light on it but that from above and its own
    gloss: float = 0.0  # Strength of the mirror image of the room in its surface
    feed: bool = False  # Its glowing parts are the channels of energy of the second stronghold room


@dataclass(slots=True)
class _Scene:
    """Everything with a place of its own in the current frame, grouped by the way it is drawn."""

    player: Mat4
    wingmen: list[Mat4]
    ghost_wingmen: list[tuple[Mat4, float]]  # Those that would block the view, and how transparent they are
    solids: list[_SolidDraw] = field(default_factory=list)
    fleet: list[_SolidDraw] = field(default_factory=list)  # Ships and what is on them fade completely into the haze
    split_pieces: list[_SolidDraw] = field(default_factory=list)
    moon: list[_SolidDraw] = field(default_factory=list)  # The tower and its parts stay visible from afar
    moon_ground: list[_SolidDraw] = field(
        default_factory=list
    )  # Plants, tanks, and traps fade into the haze with the ground
    covers: list[_SolidDraw] = field(default_factory=list)
    rocks: list[tuple[Obstacle, Mat4]] = field(default_factory=list)
    meteors: list[tuple[CrossingMeteor, Mat4]] = field(default_factory=list)
    boss_rocks: list[tuple[BossRock, Mat4]] = field(default_factory=list)
    boss_asteroid: Mat4 | None = None
    rock_stakes: list[_SolidDraw] = field(default_factory=list)
    meteor_stakes: list[_SolidDraw] = field(default_factory=list)  # Split at the player's plane like their rocks
    far_lights: AlliedView | None = None  # The other squadrons over the planet, or the craft of the far fleet
    far_groups: tuple[tuple[Mat4, float], ...] = ()  # Far formations of the alien fleet, and their opacity


@dataclass(frozen=True, slots=True)
class _Beam:
    """A laser of a tower, a boss, or a warship. While it charges, only a thin line shows where it will go."""

    start: Vec3
    end: Vec3
    outer_r: float
    core_r: float
    outer_color: tuple[float, float, float, float] = (1.0, 0.16, 0.14, 0.78)
    core_color: tuple[float, float, float, float] = (1.0, 0.96, 0.90, 0.95)
    charge: float | None = None  # From 0 to 1, or None when it fires


def _perpendicular_axes(forward: Vec3) -> tuple[Vec3, Vec3]:
    """Return two axes, right and up, at right angles to a direction."""
    ref = Vec3(0.0, 1.0, 0.0) if abs(forward.y) < 0.9 else Vec3(1.0, 0.0, 0.0)  # noqa: PLR2004
    right = forward.cross(ref).normalize()
    return right, right.cross(forward).normalize()


@dataclass(frozen=True, slots=True)
class _BarrierStyle:
    """How strongly an energy barrier shows. It fades corner by corner as the generators are destroyed."""

    two_corner_tint: tuple[float, float, float, float] = (0.48, 0.88, 1.0, 0.19)  # Faces; the alpha flickers
    one_corner_alpha: float = 0.09
    edge_width: float = 2.4
    edge_alpha: float = 0.95
    broken_edge_width: float = 1.2
    broken_edge_alpha: float = 0.24


BARRIER_STYLE = _BarrierStyle()
TOWER_BARRIER_STYLE = _BarrierStyle(  # Seen from farther away
    two_corner_tint=(0.48, 0.90, 1.0, 0.24),
    one_corner_alpha=0.12,
    edge_width=2.8,
    edge_alpha=0.98,
    broken_edge_width=1.5,
    broken_edge_alpha=0.40,
)


class GameWindow(pyglet.window.Window):
    """Window of the game: runs the stages, and draws the 3D scene and the HUD."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        caption: str = APP_TITLE,
        *,
        stage: StageId = "planet",
        play_opening: bool = False,
        debug: bool = False,
        movie: Movie | None = None,
        movie_wingmen: int = SQUADRON_WINGMEN,
        volume: int | None = None,
        settings_file: Path | None = None,
    ) -> None:
        """Open the window. With a movie, show nothing but that, with some number of wingmen left at the ending.

        The volume is in percent. Without one, the game has no sound. Changes of it are saved in the file, if given.
        """
        config = gl.Config(double_buffer=True, depth_size=24, sample_buffers=1, samples=4)  # type: ignore[abstract]
        try:
            super().__init__(width=width, height=height, caption=caption, resizable=True, config=config)
        except pyglet.window.NoSuchConfigException:
            super().__init__(width=width, height=height, caption=caption, resizable=True)

        self.debug = debug  # Show the state of the game, the settings, and the frame rate
        self._volume = MAX_VOLUME if volume is None else volume
        self._settings_file = settings_file
        self.sounds = SoundEffects(SilentSpeaker() if volume is None else open_speaker(), self._volume / MAX_VOLUME)
        self._menu = PauseMenu()
        self._had_focus = False
        self.input_manager = InputManager(window=self, on_device_lost=self.pause)

        # Visual toggles (1: Fog, 2: Shadow/Depth, 3: Edges)
        self.fog_enabled = True
        self.shadow_enabled = True
        self.edges_enabled = True

        # Shaders
        self._lit_program = create_lit_fog_program()
        self._rock_program = create_rock_program()
        self._unlit_program = create_unlit_fog_program()
        self._solid_program = create_solid_program()
        self._shadow_program = create_shadow_program()
        self._rock_texture = self._bake_tile(ROCK_TEX_UNIT, (ROCK_TEX_SIZE, ROCK_TEX_SIZE), create_rock_bake_program())
        self._cloud_texture = self._bake_tile(CLOUD_UNIT, (CLOUD_TEX_SIZE, CLOUD_TEX_SIZE), create_cloud_bake_program())
        ground_size = (GROUND_TEX_SIZE, GROUND_TEX_SIZE)
        self._ground_textures = (
            self._bake_tile(SAND_UNIT, ground_size, create_sand_bake_program()),
            self._bake_tile(GRASS_UNIT, ground_size, create_grass_bake_program()),
        )
        self._puff_texture = self._create_puff_texture()
        self._backdrop_texture = self._create_backdrop_texture()

        self._load_models()
        self._create_shapes()

        # Stage-dependent world & GPU buffers
        self._planet_gpu: _GpuMesh | None = None
        self._grass_gpu: _GpuMesh | None = None
        self._sky_program = create_sky_program()
        self._ground_program = create_ground_program()
        cube = build_box_mesh()
        self._sky_vlist = self._sky_program.vertex_list(
            cube.vertex_count, gl.GL_TRIANGLES, position=("f", cube.positions)
        )
        self._cloud_program = create_cloud_program()
        self._cloud_overlay_program = create_cloud_overlay_program()
        self._cloud_image, self._smooth_clouds = _CloudImage(CLOUD_IMAGE_UNITS), _CloudImage(SMOOTH_CLOUD_UNITS)
        self._cloud_smooth_program = create_cloud_smooth_program()
        self._cloud_smooth_vlist = self._cloud_smooth_program.vertex_list(
            3, gl.GL_TRIANGLES, position=("f", (-1.0, -1.0, 3.0, -1.0, -1.0, 3.0))
        )
        self._cloud_vlist, self._cloud_overlay_vlist = (
            program.vertex_list(cube.vertex_count, gl.GL_TRIANGLES, position=("f", cube.positions))
            for program in (self._cloud_program, self._cloud_overlay_program)
        )
        self._backdrop_program = create_backdrop_program()
        self._backdrop_vlist = self._backdrop_program.vertex_list(
            cube.vertex_count, gl.GL_TRIANGLES, position=("f", cube.positions)
        )
        self._room_draws: list[_SolidDraw] = []
        self._energy_tower_draws: list[_SolidDraw] = []
        self._tower_field_gpu: _GpuModel | None = None
        self._fleet_ship_gpus: dict[str, _GpuModel] = {}
        self._split_wedge_gpu: _GpuModel | None = None
        self._repair_pillars_gpu: _GpuModel | None = None
        self._moon_floor_gpu: _GpuMesh | None = None
        self._moon_city_gpu: _GpuModel | None = None
        self._moon_shadow_maps: tuple[_ShadowMap, _ShadowMap] | None = None  # The near and the far one
        self._moon_shadow_matrices = (Mat4(), Mat4())
        self._dust_vlist: pyglet.graphics.vertexdomain.VertexList | None = None
        self.world = GameWorld(stage=stage)
        self._movie = movie
        self.opening_time: float | None = None
        self.ending_time: float | None = None
        self._movie_render_scale = MOVIE_RENDER_SCALES[0]
        self._movie_measure_elapsed = 0.0
        self._movie_measure_frame_time = 0.0
        self._movie_measure_samples = 0
        self._movie_fast_windows = 0
        self._movie_target_size = (0, 0)
        self._movie_color_texture = gl.GLuint()
        self._movie_depth_buffer = gl.GLuint()
        self._movie_framebuffer = gl.GLuint()
        self._movie_blit_program: pyglet.graphics.shader.ShaderProgram | None = None
        self._movie_blit_quad: pyglet.graphics.vertexdomain.VertexList | None = None
        self._launch_part_bounds: dict[str, tuple[Vec3, Vec3]] = {}
        self._opening_part_visibility: tuple[tuple[frozenset[str], frozenset[str]], ...] = ()
        self._sun_dir = Vec3(*DAWN_SUN_DIR)
        self._deep_light_top = SHAFT_LIGHT_TOP
        self._load_stage(stage)
        self._skip_held = False
        self._plays_arrival = play_opening  # Neither that nor the title when the game starts directly at a stage
        self._stage_results: list[StageResult] = []  # Of the stages before this one
        self._is_campaign = play_opening  # Only those who have come all the way from the first stage see the ending
        if (play_opening and stage == "space") or movie == "opening":
            self.opening_time = 0.0
            self._prepare_opening()
        elif movie == "ending":
            self._start_ending(tuple(range(1, movie_wingmen + 1)), SAMPLE_RESULTS)

        self._create_hud(width, height)
        self._create_hud_marks()
        self._prev_fire_buttons: frozenset[str] = frozenset()
        self._prev_switch_view = False

        gl.glClearColor(FOG_COLOR[0], FOG_COLOR[1], FOG_COLOR[2], 1.0)
        pyglet.clock.schedule_interval(self.update, 1.0 / 60.0)

    def _load_models(self) -> None:
        """Upload the models that all stages share."""
        self._player_gpu = self._load_solid("player")
        self._player_parts = [self._load_wreck("player", sequence) for sequence in PLAYER_WRECK_SEQUENCES]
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
        self._rock_gpu = _GpuMesh(build_rock_mesh(), self._rock_program, self._unlit_program)
        self._box_gpu = _GpuMesh(build_box_mesh(), self._lit_program, self._unlit_program)
        self._beacon_gpu = self._load_solid("beacon")
        self._turret_gpus = {name: self._load_solid(name) for name in ("turret", "small_turret", "heavy_turret")}
        self._moon_tower_gpu = self._load_solid("moon_tower")
        self._moon_laser_cannon_gpu = self._load_solid("laser_cannon")
        self._moon_tower_panel_gpu = self._load_solid("tower_panel")
        self._moon_tower_pillar_gpu = self._load_solid("tower_pillar")
        self._moon_plant_gpus = {kind: self._load_solid(kind) for kind in ("refinery", "collector")}
        self._stronghold_boss_gpus = tuple(self._load_solid(name) for name in STRONGHOLD_BOSS_SHAPES)
        self._hull_parasite_gpu = self._load_solid("leech")
        self._boss_pod_gpu = self._load_solid("boss_pod")
        self._beacon_carrier_gpu = self._load_solid("boss")
        self._barrier_gen_gpu = self._load_solid("generator")
        self._boss_asteroid_gpu = _GpuMesh(build_boss_asteroid_mesh(), self._rock_program, self._unlit_program)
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

    def _upload(self, mesh: FlatMeshData | LineMeshData, mode: int) -> pyglet.graphics.vertexdomain.VertexList:
        """Upload an unlit mesh with a color for each vertex."""
        return self._unlit_program.vertex_list(
            mesh.vertex_count,
            mode,
            position=("f", mesh.positions),
            color=("f", mesh.colors),
        )

    def _create_shapes(self) -> None:
        """Upload the simple unlit shapes: lines, rings, discs, beams, and stars."""
        roof_positions = build_holed_square(HALL_ROOF_HALF, STRONGHOLD_OCULUS_RADIUS)
        self._roof_cover_vlist = self._unlit_program.vertex_list(
            len(roof_positions) // 3,
            gl.GL_TRIANGLES,
            position=("f", roof_positions),
            color=("f", (0.0, 0.0, 0.0, 1.0) * (len(roof_positions) // 3)),
        )
        jet_positions, jet_colors = build_jet()
        self._jet = self._unlit_program.vertex_list(
            len(jet_positions) // 3, gl.GL_TRIANGLES, position=("f", jet_positions), color=("f", jet_colors)
        )
        glow_positions, glow_colors = build_glow_disc()
        self._glow_disc_vlist = self._unlit_program.vertex_list(
            len(glow_positions) // 3,
            gl.GL_TRIANGLES,
            position=("f", glow_positions),
            color=("f", glow_colors),
        )
        self._gravity_stake_gpu = _GpuModel(build_gravity_stake(), self._solid_program, self._unlit_program)
        halo_positions, halo_colors = build_gravity_halo()
        self._gravity_halo = self._unlit_program.vertex_list(
            len(halo_positions) // 3, gl.GL_TRIANGLES, position=("f", halo_positions), color=("f", halo_colors)
        )
        flame_orb = build_sphere_mesh(radius=1.0, rings=5, segments=10)
        blast = build_sphere_mesh(radius=1.0, rings=12, segments=20)
        self._blast_vlist = self._unlit_program.vertex_list(
            blast.vertex_count,
            gl.GL_TRIANGLES,
            position=("f", blast.positions),
            color=("f", (1.0,) * (blast.vertex_count * 4)),
        )
        self._flame_orb_vlist = self._upload(flame_orb, gl.GL_TRIANGLES)
        self._barrier_face_vlist = self._unlit_program.vertex_list(
            3,
            gl.GL_TRIANGLES,
            position=("f", (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)),
            color=("f", (1.0, 1.0, 1.0, 1.0) * 3),
        )

        ring_guide = build_ring_guide_mesh(segments=80, dashes=80, dash_ratio=0.55)
        self._ring_guide_vlist = self._upload(ring_guide, gl.GL_LINES)
        unit_circle = build_ring_guide_mesh(segments=36, color=(1.0, 1.0, 1.0, 1.0))
        self._unit_circle_vlist = self._upload(unit_circle, gl.GL_LINES)
        beam_cyl = build_beam_cylinder_mesh(radius=1.0, segments=12)
        self._beam_cyl_vlist = self._upload(beam_cyl, gl.GL_TRIANGLES)
        lockon_circle = build_lockon_circle_mesh()
        self._lockon_circle_vlist = self._upload(lockon_circle, gl.GL_LINES)
        self._laser_line_vlist = self._unlit_program.vertex_list(
            2,
            gl.GL_LINES,
            position=("f", (0.0, 0.0, 0.0, 0.0, 0.0, -1.0)),
            color=("f", (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)),
        )

        shot_data = build_shot_mesh()
        self._shot_vlist = self._upload(shot_data, gl.GL_TRIANGLES)

        shadow_disc, shadow_ring = build_shadow_disc_mesh()
        self._shadow_disc_vlist = self._upload(shadow_disc, gl.GL_TRIANGLES)
        self._shadow_ring_vlist = self._upload(shadow_ring, gl.GL_LINES)
        # Same white dashes as the formation ring
        marker = build_ring_guide_mesh(
            segments=SUPPLY_MARKER_DASHES * 3, color=(1.0, 1.0, 1.0, 1.0), dashes=SUPPLY_MARKER_DASHES, dash_ratio=0.55
        )
        self._supply_marker_vlist = self._upload(marker, gl.GL_LINES)
        self._depth_line_vlist = self._unlit_program.vertex_list(
            MAX_DEPTH_DASHES * 2,
            gl.GL_LINES,
            position=("f", (0.0,) * (MAX_DEPTH_DASHES * 6)),
            color=("f", (1.0, 1.0, 1.0, 0.0) * (MAX_DEPTH_DASHES * 2)),
        )

        self._far_group_vlist = self._upload(build_far_group_mesh(), gl.GL_TRIANGLES)
        stars = build_starfield_mesh()
        self._stars_vlist = self._upload(stars, gl.GL_POINTS)

    def _create_hud(self, width: int, height: int) -> None:
        """Create the labels and meters of the 2D HUD."""
        self._hud_batch = pyglet.graphics.Batch()
        self._debug_batch = pyglet.graphics.Batch()
        self._fps_display = pyglet.window.FPSDisplay(self)
        self._status_label = pyglet.text.Label(
            "",
            x=12,
            y=height - 24,
            font_size=12,
            color=(230, 238, 250, 255),
            batch=self._debug_batch,
        )
        self._visual_label = pyglet.text.Label(
            "",
            x=12,
            y=height - 46,
            font_size=10,
            color=(155, 205, 240, 255),
            batch=self._debug_batch,
        )
        self._help_label = pyglet.text.Label(
            "Move: L-Stick/WASD | Aim: R-Stick/Arrows/IJKL | Fire (Hold:Laser+Lock / Release:Missile): A/RT/Space | LB/V:View | Start/P:Pause | 1:Fog 2:Mark 3:Edges Y:InvertY M:Mute Esc:Quit",
            x=12,
            y=14,
            font_size=10,
            color=(170, 182, 200, 255),
            batch=self._hud_batch,
        )
        self._wingman_dots = [
            pyglet.shapes.Circle(
                HUD_MARGIN + WINGMAN_DOT_PITCH * (idx + 0.5),
                0,
                WINGMAN_DOT_RADIUS,
                color=WINGMAN_DOT_COLOR,
                batch=self._hud_batch,
            )
            for idx in range(SQUADRON_WINGMEN)
        ]
        # In place of the dots of the wingmen lost
        self._lost_wingman_rings = [
            pyglet.shapes.Arc(
                dot.x,
                0,
                WINGMAN_DOT_RADIUS - 0.5,
                segments=24,
                thickness=1,
                color=WINGMAN_DOT_COLOR,
                batch=self._hud_batch,
            )
            for dot in self._wingman_dots
        ]
        self._hp_back = pyglet.shapes.Rectangle(
            HP_BAR_X, 0, HP_BAR_WIDTH, 12, color=(40, 46, 60, 190), batch=self._hud_batch
        )
        self._hp_fill = pyglet.shapes.Rectangle(
            HP_BAR_X,
            0,
            HP_BAR_WIDTH,
            12,
            color=(90, 225, 140, 235),
            batch=self._hud_batch,
            group=pyglet.graphics.Group(1),
        )
        tick_pitch = HP_BAR_WIDTH / MISSILE_CAPACITY
        self._missile_ticks = [
            pyglet.shapes.Rectangle(
                HUD_MARGIN + idx * tick_pitch + idx // MISSILE_GROUP * MISSILE_GROUP_GAP,
                0,
                tick_pitch - MISSILE_TICK_GAP,
                8,
                color=MISSILE_EMPTY_COLOR,
                batch=self._hud_batch,
            )
            for idx in range(MISSILE_CAPACITY + UPGRADE_MISSILES * MAX_MISSILE_UPGRADES)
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
        # What the points of the stage consist of, their sum, and the total, below the message after a clear
        self._result_labels = [
            [
                pyglet.text.Label(
                    "",
                    anchor_x=anchor,
                    anchor_y="center",
                    font_size=16,
                    color=(240, 246, 255, 255),
                    batch=self._hud_batch,
                )
                for _, anchor in RESULT_LINE_COLUMNS
            ]
            for _ in range(MAX_RESULT_LINES)
        ]
        self._score_label = pyglet.text.Label(
            "",
            x=width - 16,
            y=height - 24,
            anchor_x="right",
            font_size=12,
            color=(240, 246, 255, 255),
            batch=self._hud_batch,
        )
        self._stage_title = pyglet.text.Label("", anchor_x="center", anchor_y="center", weight="bold")
        self._blackout = pyglet.shapes.Rectangle(0, 0, width, height, color=(0, 0, 0, 255))
        self._pause_title = pyglet.text.Label(
            "", anchor_x="center", anchor_y="center", weight="bold", color=(239, 248, 255, 255)
        )
        self._menu_labels = [pyglet.text.Label("", anchor_x="center", anchor_y="center") for _ in range(2)]
        self._volume_back = pyglet.shapes.Rectangle(0, 0, 1, 1, color=(70, 82, 104, 255))
        self._volume_fill = pyglet.shapes.Rectangle(0, 0, 1, 1)
        self._pause_hint = pyglet.text.Label("", anchor_x="center", anchor_y="center", color=(172, 211, 235, 255))
        self._layout_hud(width, height)

    def _create_hud_marks(self) -> None:
        """Create the parts of the 2D HUD that follow the aim and the targets."""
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
            for _ in range(MAX_LOCKONS + UPGRADE_LOCKONS * MAX_MISSILE_UPGRADES)
        ]
        for group in self._lockon_mark_lines:
            for line in group:
                line.visible = False
        # Points of the targets that the player has destroyed
        self._score_popup_labels = [
            pyglet.text.Label(
                "",
                anchor_x="center",
                anchor_y="center",
                font_size=SCORE_POPUP_FONT_SIZE,
                color=SCORE_POPUP_COLOR,
                batch=self._hud_batch,
            )
            for _ in range(MAX_SCORE_POPUPS)
        ]
        # Translucent screen-edge warning triangles for incoming off-screen meteors
        self._warning_triangles = [
            pyglet.shapes.Triangle(0, 0, 0, 0, 0, 0, color=(255, 140, 45, 120), batch=self._hud_batch)
            for _ in range(MAX_WARNING_TRIANGLES)
        ]
        for tri in self._warning_triangles:
            tri.visible = False

    def _rebuild_moon_terrain_mesh(self) -> None:
        if self.world.stage == "moon":
            self._moon_city_gpu = _GpuModel(
                build_moon_city(self.world.crater_ridges), self._solid_program, self._unlit_program
            )
            self._moon_floor_gpu = _GpuMesh(
                build_moon_floor_mesh(ridges=self.world.crater_ridges),
                self._rock_program,
                self._unlit_program,
            )
        else:
            self._moon_floor_gpu = None
            self._moon_city_gpu = None

    def _delete_moon_shadow_maps(self) -> None:
        for shadow_map in self._moon_shadow_maps or ():
            shadow_map.delete()
        self._moon_shadow_maps = None

    def _build_room(self, layer: StrongholdLayer) -> list[_SolidDraw]:
        """Return the walls, floor, and ceiling of a stronghold room, and the scenery in it."""
        r, g, b, _ = layer.room_tint
        tint = (r, g, b)
        floor = Mat4.from_translation(Vec3(0.0, layer.floor_y, 0.0))
        ceiling = Mat4.from_translation(Vec3(0.0, layer.ceiling_y, 0.0))
        up = Vec3(0.0, 1.0, 0.0)
        if layer.shape == "dome":
            tint = (r * VAULT_SHADE, g * VAULT_SHADE, b * VAULT_SHADE)
            draws = [
                _SolidDraw(self._load_solid(name), floor, tint=tint, lamp=VAULT_LAMP, fill=ROOM_FILL, feed=True)
                for name in ("dome_wall", "dome_floor")
            ]
            work_gpus = {name: self._load_solid(name) for name in {station.model for station in WORKSTATIONS}}
            for station in WORKSTATIONS:
                spot = Mat4.from_translation(Vec3(station.x, 0.0, station.z)) @ Mat4.from_rotation(station.yaw, up)
                draws.append(_SolidDraw(work_gpus[station.model], floor @ spot, tint=tint))
            return draws
        if layer.shape == "shaft":
            band_gpu = self._load_solid("shaft_wall")
            bands = round(layer.room_height / SHAFT_BAND_HEIGHT)
            shade = (r * SHAFT_WALL_SHADE, g * SHAFT_WALL_SHADE, b * SHAFT_WALL_SHADE)
            draws = [_SolidDraw(self._load_solid("shaft_ceiling"), ceiling, tint=shade, fill=ROOM_FILL)]
            for band in range(bands):
                model = floor @ Mat4.from_translation(up * (band * SHAFT_BAND_HEIGHT))
                draws.append(
                    _SolidDraw(band_gpu, model, tint=shade, lamp=SHAFT_LAMP, guide=SHAFT_GUIDE, fill=ROOM_FILL)
                )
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
        self._end_opening()
        self._end_ending()
        self._plays_arrival = True
        previous = self.world
        self.world = GameWorld(stage=stage, squadron=squadron, close_view=previous.close_view)
        self.world.player_wreck_variant = previous.player_wreck_variant
        self._planet_gpu = None
        self._grass_gpu = None
        self._energy_tower_draws = []
        self._tower_field_gpu = None
        self._fleet_ship_gpus = {}
        self._split_wedge_gpu = None
        self._repair_pillars_gpu = None
        self._moon_floor_gpu = None
        self._moon_city_gpu = None
        self._delete_moon_shadow_maps()
        self._room_draws = []
        self._dust_vlist = None

        if self.world.planet is not None:
            planet = self.world.planet
            self._planet_gpu = _GpuMesh(build_planet_mesh(planet), self._ground_program, self._unlit_program)
            frames = self.world.rail.sample_frames
            route = [f.position for f in frames if f.position.y < PLANET_GRASS_ALTITUDE]
            self._grass_gpu = _GpuMesh(build_grass_mesh(planet, route), self._lit_program, self._unlit_program)
            self._energy_tower_draws = self._build_energy_towers()
            field_model = build_tower_field_model(
                build_tower_field(route), load_model("energy_tower"), TOWER_FIELD_FOOT
            )
            self._tower_field_gpu = _GpuModel(field_model, self._solid_program, self._unlit_program)
        elif stage == "moon":
            self._rebuild_moon_terrain_mesh()
            self._moon_shadow_maps = (
                _ShadowMap(SHADOW_UNIT, MOON_NEAR.size),
                _ShadowMap(FAR_SHADOW_UNIT, MOON_FAR.size),
            )
        elif stage == "stronghold":
            self._room_draws = [d for layer in self.world.stronghold_layers for d in self._build_room(layer)]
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
                self._split_wedge_gpu = self._load_solid("split_wedge")
            dust = build_spacedust_mesh(tuple(f.position for f in self.world.rail.sample_frames))
            self._dust_vlist = self._upload(dust, gl.GL_POINTS)

        number = STAGE_ORDER.index(stage) + 1
        self.set_caption(f"{APP_TITLE} - {number:02}/{STAGE_TITLES[stage].title()}")

    def on_resize(self, width: int, height: int) -> None:
        super().on_resize(width, height)
        self._layout_hud(width, height)
        if self.opening_time is not None and self._launch_part_bounds:
            self._build_opening_part_visibility()

    def _layout_hud(self, width: int, height: int) -> None:
        self._status_label.y = height - 24
        self._visual_label.y = height - 46
        meter_y = height - (68 if self.debug else 24)  # Below the lines for debugging, if they are there
        self._hp_back.y = self._hp_fill.y = meter_y
        for mark in (*self._wingman_dots, *self._lost_wingman_rings):
            mark.y = meter_y + 6
        for tick in self._missile_ticks:
            tick.y = meter_y - 14
        self._message_label.x = width // 2
        self._message_label.y = height * 3 // 4
        for idx, labels in enumerate(self._result_labels):
            for label, (x, _) in zip(labels, RESULT_LINE_COLUMNS, strict=True):
                label.x = width // 2 + x
                label.y = height * 3 // 4 - 38 - 28 * idx
        self._score_label.x = width - 16
        self._score_label.y = height - 24

    def on_key_press(self, symbol: int, _modifiers: int) -> None:
        if symbol == key.ESCAPE:
            self.close()
        elif symbol == KEY_TOGGLE_FOG:
            self.fog_enabled = not self.fog_enabled
        elif symbol == KEY_TOGGLE_SHADOW:
            self.shadow_enabled = not self.shadow_enabled
        elif symbol == KEY_TOGGLE_EDGES:
            self.edges_enabled = not self.edges_enabled
        elif symbol == key.Y:
            self.input_manager.invert_y = not self.input_manager.invert_y
        elif symbol == key.M:
            self.sounds.muted = not self.sounds.muted
        elif symbol == key.O:
            self._menu.open_settings()

    def on_activate(self) -> None:
        self._had_focus = True

    def on_deactivate(self) -> None:
        """Pause when the window loses the focus. It stays paused when the focus returns."""
        # X11 may report a loss while the window opens, before it has ever had the focus
        if self._had_focus:
            self.pause()

    def pause(self) -> None:
        """Stop the game or the movie until the player resumes it."""
        self._menu.pause()

    def _change_volume(self, direction: int) -> None:
        """Make the sound louder or quieter by a step, let it be heard, and save it."""
        self._volume = step_volume(self._volume, direction)
        self.sounds.volume = self._volume / MAX_VOLUME
        self.sounds.muted = False
        self.sounds.sample()
        if self._settings_file is not None:
            save_volume(self._settings_file, self._volume)

    def _restart_stage(self) -> None:
        self._plays_arrival = True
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
            self._stage_results.append(world.stage_result)
            self._load_stage(world.next_stage, world.squadron_after_stage())

    def _hud_message(self) -> str:
        """Return the large message in the upper part of the screen."""
        world = self.world
        if world.mission_failed:
            return "MISSION FAILED - PRESS FIRE TO RETRY" if world.mission_failed_age >= RETRY_DELAY else ""
        debrief = world.debrief
        if debrief is not None:
            if world.next_stage is None:
                return "" if self._is_campaign else "ALL STAGES CLEARED!"  # The ending follows at once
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
        if world.stronghold_stage.is_sweep_coming:
            return "LASERS FROM ABOVE - CHANGE HEIGHT!"
        if world.sweep_pause is not None and world.stronghold_stage.is_pillar_ahead:
            return "MOVE LEFT OR RIGHT TO CLEAR THE WAY!"
        if world.planet_stage.siege_reserves_rising:
            return "RESERVE MORTARS RISING!"
        if world.turbulence > 0.25:  # noqa: PLR2004
            return "ATMOSPHERIC ENTRY - CONTROLS UNSTABLE"
        return ""

    def _result_lines(self) -> list[tuple[str, str, str]]:
        """Return what the points of the stage consist of, their sum, and the total once it is cleared.

        Each line has a name, the points, and the time of a boss fight.
        """
        world = self.world
        if world.debrief is None or world.mission_failed or (self._is_campaign and world.next_stage is None):
            return []
        is_single = len(world.boss_results) == 1
        return [
            ("ENEMY SCORE", f"{world.enemy_score:,}", ""),
            ("SQUADRON BONUS", f"+{world.squadron_bonus:,}", ""),
            *(
                (f"BOSS{'' if is_single else f' #{number}'} SPEED BONUS", f"+{points:,}", f"({seconds}s)")
                for number, (seconds, points) in enumerate(world.boss_results, start=1)
            ),
            ("STAGE SCORE", f"{world.stage_score:,}", ""),
            ("TOTAL SCORE", f"{world.player.score:,}", ""),
        ]

    def on_close(self) -> None:
        self.input_manager.close()
        self._delete_moon_shadow_maps()
        if self._movie_blit_quad is not None:
            self._movie_blit_quad.delete()
        if self._movie_framebuffer.value:
            gl.glDeleteFramebuffers(1, self._movie_framebuffer)
        if self._movie_color_texture.value:
            gl.glDeleteTextures(1, self._movie_color_texture)
        if self._movie_depth_buffer.value:
            gl.glDeleteRenderbuffers(1, self._movie_depth_buffer)
        if self._rock_texture.value:
            gl.glDeleteTextures(1, self._rock_texture)
        self._cloud_image.delete()
        self._smooth_clouds.delete()
        if self._cloud_texture.value:
            gl.glDeleteTextures(1, self._cloud_texture)
        for texture in self._ground_textures:
            gl.glDeleteTextures(1, texture)
        if self._puff_texture.value:
            gl.glDeleteTextures(1, self._puff_texture)
        if self._backdrop_texture.value:
            gl.glDeleteTextures(1, self._backdrop_texture)
        super().on_close()

    def update(self, dt: float) -> None:
        clamped_dt = min(dt, MAX_DT)
        inp = self.input_manager.poll()
        if self._menu.update(inp, dt):
            if self._menu.volume_change:
                self._change_volume(self._menu.volume_change)
            # What is pressed meanwhile is not a new press after the pause
            self._prev_fire_buttons = inp.fire_buttons
            self._prev_switch_view = inp.switch_view
            self.sounds.hush()
            return
        inp = self._menu.without_menu_buttons(inp)
        if self.ending_time is not None:
            if self.ending_time < ending.duration(self._ending_slots):
                self._record_movie_performance(dt)
            self._update_ending(dt, fire_pressed=bool(inp.fire_buttons - self._prev_fire_buttons))
            self._prev_fire_buttons = inp.fire_buttons
            self._skip_held = inp.fire
            return
        if self.opening_time is not None:
            self._record_movie_performance(dt)
            self.opening_time += min(dt, 0.1)
            self.sounds.launch(self.opening_time)
            if self._skip_held:
                self._skip_held = inp.fire  # Still from the result of the ending
                return
            if not inp.fire and self.opening_time < opening.DURATION:
                return
            if self._movie == "opening":
                self.close()
                return
            self._end_opening()
            self._skip_held = inp.fire
            self._prev_switch_view = inp.switch_view
            clamped_dt = 0.0
        if self._skip_held or self._is_arriving:
            self._skip_held = self._skip_held and inp.fire
            inp = replace(inp, fire=False, fire_buttons=frozenset())
        if inp.switch_view and not self._prev_switch_view:
            self.world.close_view = not self.world.close_view
        self._prev_switch_view = inp.switch_view
        self.world.update(clamped_dt, inp)
        roar = 0.0 if self.world.mission_failed else self.world.turbulence
        self.sounds.update(
            self.world.events,
            clamped_dt,
            has_air=self.world.has_air,
            roar=roar,
            boss_beam=self.world.boss_beam_active,
            boss_beam_pan=self.world.boss_beam_pan,
            hover=self.world.hover_power,
            jet_rate=self.world.jet_rate if self.world.player.hp > 0 else 0.0,
        )
        self._handle_stage_flow(fire_pressed=bool(inp.fire_buttons - self._prev_fire_buttons))
        self._prev_fire_buttons = inp.fire_buttons
        if self._ending_flash >= 1.0:
            results = (*self._stage_results, self.world.stage_result)
            self._start_ending(tuple(wm.slot_index for wm in self.world.wingmen), results)
            return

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
            elif self.world.fleet_stage.fleet_boss_engaged and self.world.active_boss is not None:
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
        elif self.world.planet_stage.siege_engaged and self.world.active_boss is not None:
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
            f"Lock: {lock_count}/{player.lock_limit} | Missiles: {player.missiles_ready} | {stage_info} | {player.section_name} | {inp.device_name}"
        )
        for idx, (dot, ring) in enumerate(zip(self._wingman_dots, self._lost_wingman_rings, strict=True)):
            dot.visible = idx < self.world.wingmen_left
            ring.visible = not dot.visible
        hp_ratio = player.hp / player.max_hp
        self._hp_fill.width = max(1, round(HP_BAR_WIDTH * hp_ratio))
        self._hp_fill.color = (90, 225, 140, 235) if hp_ratio > 0.6 else (255, 196, 70, 235)  # noqa: PLR2004
        if hp_ratio <= 0.3:  # noqa: PLR2004
            self._hp_fill.color = (255, 84, 64, 235)
        ready_color = MISSILE_COLOR if player.missiles_ready >= player.max_lockons else MISSILE_LOW_COLOR
        for idx, tick in enumerate(self._missile_ticks):
            tick.visible = idx < player.missile_capacity
            if idx < player.missiles_ready:
                tick.color = ready_color
            else:
                tick.color = MISSILE_RELOAD_COLOR if idx == player.missiles_ready else MISSILE_EMPTY_COLOR
        self._message_label.text = self._hud_message()
        self._score_label.text = f"SCORE: {player.score:,}"
        result_lines = self._result_lines()
        for idx, labels in enumerate(self._result_labels):
            texts = result_lines[idx] if idx < len(result_lines) else ("", "", "")
            for result_label, text in zip(labels, texts, strict=True):
                result_label.text = text
        self._visual_label.text = (
            f"Stage: {self.world.stage.upper()}  "
            f"[V] View: {'CLOSE' if self.world.close_view else 'FAR'}  "
            f"[1] Fog: {'ON' if self.fog_enabled else 'OFF'}  "
            f"[2] Mark: {'ON' if self.shadow_enabled else 'OFF'}  "
            f"[3] Edges: {'ON' if self.edges_enabled else 'OFF'}  "
            f"[Y] InvertY: {'ON' if self.input_manager.invert_y else 'OFF'}  "
            f"[M] Sound: {'OFF' if self.sounds.muted else 'ON'}"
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
            flare_rad=LEVEL_FLARE_RAD + p.pitch_angle,
        )
        basis = build_basis_matrix(p.world_pos, ship_r, ship_u, ship_f)
        evade_yaw = (
            -self.world.asteroid_evade_sign * 0.34 * self.world.asteroid_evade_turn
            if self.world.stage == "asteroid" and self.world.asteroid_cleared
            else 0.0
        )
        attitude = Mat4.from_rotation(p.aim_yaw + evade_yaw, Vec3(0.0, 1.0, 0.0)) @ Mat4.from_rotation(
            p.bank_angle, Vec3(0.0, 0.0, 1.0)
        )
        return basis @ attitude

    def _cover_draw(self, pillar: CoverPillar) -> _SolidDraw:
        """Return the model of a stronghold tower or pillar where it stands."""
        gpu = self._cover_gpus[pillar.kind]
        shade = 1.0 if pillar.kind == "tower" else VAULT_COLUMN_SHADE
        tint, lamp = (shade, shade, shade), 1.0 / shade
        if pillar.kind == "gun_column":
            back = pillar.facing * -1.0
            up = Vec3(0.0, 1.0, 0.0)
            foot = Vec3(pillar.base.x, pillar.slide_y, pillar.base.z)
            return _SolidDraw(gpu, build_basis_matrix(foot, back.cross(up), up, back), tint=tint, lamp=lamp)
        return _SolidDraw(gpu, Mat4.from_translation(pillar.base), tint=tint, lamp=lamp)

    @property
    def _boss_fill(self) -> float:
        """Return the strength of the plain light on a boss of the stronghold, which would drown the mirrored lights."""
        return 1.0 + (BOSS_FILL - 1.0) * self._stronghold_depth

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
        place = Mat4.from_translation(boss.position) @ self.world.stronghold_stage.stronghold_boss_orientation(boss)
        return _SolidDraw(
            self._stronghold_boss_gpus[boss.layer_index], place, lamp=lamp, gloss=BOSS_GLOSS, fill=self._boss_fill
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
        base_flare = OUTWARD_FLARE_RAD if self.world.stage in ("space", "asteroid", "fleet") else LEVEL_FLARE_RAD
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
        return Mat4.from_translation(pos) @ beacon_orientation(spin)

    def _meteor_model_matrix(self, pos: Vec3, rot_x: float, rot_y: float, scale: Vec3) -> Mat4:
        return (
            Mat4.from_translation(pos)
            @ Mat4.from_rotation(rot_y, Vec3(0.0, 1.0, 0.0))
            @ Mat4.from_rotation(rot_x, Vec3(1.0, 0.0, 0.0))
            @ Mat4.from_scale(scale)
        )

    def _update_edge_warnings(self, projection: Mat4, view: Mat4) -> None:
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
        # In the close view, the sentries behind the player are out of sight
        for enemy in self.world.enemies:
            if enemy.alive and enemy.sentry_state == "tailing":
                w = compute_edge_warning(
                    enemy.position, enemy.radius, projection, view, self.width, self.height, pulse=pulse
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

    def _update_score_popups(self, projection: Mat4) -> None:
        """Let the points rise from the places of the destroyed targets and fade."""
        popups = self.world.score_popups
        for idx, label in enumerate(self._score_popup_labels):
            popup = popups[idx] if idx < len(popups) else None
            spot = _project_to_screen(popup.place, projection, Mat4(), self.width, self.height) if popup else None
            if popup is None or spot is None:
                label.visible = False
                continue
            title = (
                "SQUADRON "
                if popup.is_bonus
                else "LOCK-ON "
                if popup.is_upgrade
                else "SPEED "
                if popup.is_speed
                else ""
            )
            text = f"{title}+{popup.points}"
            if label.text != text:
                label.text = text
            rise = (BONUS_POPUP_OFFSET if title else SCORE_POPUP_OFFSET) + SCORE_POPUP_RISE * popup.progress
            label.position = (round(spot[0]), round(spot[1] + rise), 0.0)
            label.opacity = round(SCORE_POPUP_COLOR[3] * min(1.0, 2.0 * (1.0 - popup.progress)))
            label.visible = True

    def _load_solid(self, name: str) -> _GpuModel:
        return _GpuModel(load_model(name), self._solid_program, self._unlit_program)

    def _load_wreck(self, shape: str, sequence: WreckSequence) -> list[tuple[WreckPart, _GpuModel]]:
        parts = build_wreck_parts(load_model(f"{shape}_wreck"), sequence)
        return [(part, _GpuModel(part.model, self._solid_program, self._unlit_program)) for part in parts]

    def _current_fog_color(self) -> tuple[float, float, float]:
        if self.world.stage == "stronghold":
            low, high = SHAFT_DARK_HEIGHTS
            t = max(0.0, min(1.0, (self.world.camera.position.y - low) / (high - low)))
            hall = 1.0 - self._stronghold_depth
            room = [a + (c - a) * hall for a, c in zip(VAULT_FOG_COLOR, STRONGHOLD_FOG_COLOR, strict=True)]
            # All black above the roof, as the stage goes on from the shaft in which the last one ended
            roof = self.world.stronghold_layers[0].ceiling_y + HALL_ROOF_THICKNESS
            inside = max(0.0, min(1.0, (roof - self.world.camera.position.y) / HALL_ENTRY_DEPTH))
            r, g, b = ((a + (c - a) * t) * inside for a, c in zip(SHAFT_FOG_COLOR, room, strict=True))
            return (r, g, b)
        if self.world.stage == "asteroid":
            return BELT_FOG_COLOR
        if self.world.stage == "fleet":
            return FLEET_FOG_COLOR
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
    def _stronghold_depth(self) -> float:
        """Return how far the camera has left the lit first room of the stronghold: 0 inside it, 1 in the dark ones."""
        if self.world.stage != "stronghold":
            return 0.0
        low, high = VAULT_HEIGHTS
        return max(0.0, min(1.0, (high - self.world.camera.position.y) / (high - low)))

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
        height = self._sun_dir.normalize().dot(zenith) - self._planet_horizon
        t = max(0.0, min(1.0, height / DAWN_SUNLIGHT_RANGE))
        return t * t * (3.0 - 2.0 * t)

    @property
    def _planet_fog_far(self) -> float:
        altitude = max(0.0, self.world.camera.position.y)
        return PLANET_FOG_FAR + (PLANET_FOG_CLIMB[0] + PLANET_FOG_CLIMB[1] * altitude) * altitude

    def _configure_dawn(self, program: pyglet.graphics.shader.ShaderProgram) -> None:
        """Set the uniforms that the sky and the ground of the planet share."""
        self._configure_daylight(program)
        program["air"] = self._planet_air

    def _configure_daylight(self, program: pyglet.graphics.shader.ShaderProgram) -> None:
        """Set the uniforms of the sun, and of what hides the sky from the player."""
        underground = (PLANET_UNDERGROUND_ALTITUDE - self.world.player.world_pos.y) / 22.0
        color = self._current_fog_color()
        flash = max(0.0, self.world.hit_flash_timer) * 1.4
        program["sun_dir"] = tuple(self._sun_dir)
        program["sunlight"] = self._planet_sunlight
        program["veil_color"] = (min(1.0, color[0] + flash), color[1], color[2])
        program["veil"] = max(0.0, min(1.0, max(self.world.turbulence * 0.8, underground, flash)))

    def _configure_sky(self, program: pyglet.graphics.shader.ShaderProgram) -> None:
        """Set the uniforms that the sky and its clouds share."""
        zenith = (self.world.camera.position - PLANET_SPHERE_CENTER).normalize()
        program["zenith_dir"] = (zenith.x, zenith.y, zenith.z)
        program["horizon"] = self._planet_horizon

    def _draw_dawn_sky(self) -> None:
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        with self._sky_program:
            self._configure_dawn(self._sky_program)
            self._configure_sky(self._sky_program)
            self._sky_vlist.draw(gl.GL_TRIANGLES)

    def _draw_clouds(self, coarseness: float = CLOUD_COARSENESS, fineness: float = 0.0) -> None:
        """Draw the layer of clouds over the planet. Everything solid has to be there already, as it may hide them."""
        eye = self.world.camera.position
        program = self._cloud_program
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_BLEND)
        with self._cloud_image.drawing(coarseness) as screen, program:
            self._configure_daylight(program)
            self._configure_sky(program)
            program["camera_pos"] = (eye.x, eye.y, eye.z)
            program["camera_height"] = (eye - PLANET_SPHERE_CENTER).length() - PLANET_SPHERE_RADIUS
            program["planet_radius"] = PLANET_SPHERE_RADIUS
            program["cloud_heights"] = CLOUD_HEIGHTS
            program["pixel"] = 2.0 * coarseness / (self.projection[5] * screen[1])
            program["cloud_map"] = CLOUD_UNIT
            program["puff_map"] = PUFF_UNIT
            program["fineness"] = fineness
            self._cloud_vlist.draw(gl.GL_TRIANGLES)
        program = self._cloud_smooth_program
        with self._smooth_clouds.drawing(coarseness), program:
            program["cloud_image"], program["cloud_distance"] = CLOUD_IMAGE_UNITS
            self._cloud_smooth_vlist.draw(gl.GL_TRIANGLES)

        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDepthMask(gl.GL_FALSE)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA)
        program = self._cloud_overlay_program
        with program:
            program["cloud_image"], program["cloud_distance"] = SMOOTH_CLOUD_UNITS
            program["screen"] = screen
            program["spread"] = 0.5 if fineness > 0.0 and coarseness > 1.0 else 0.0
            self._cloud_overlay_vlist.draw(gl.GL_TRIANGLES)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)
        gl.glEnable(gl.GL_CULL_FACE)

    def _dust_grains(self) -> float:
        """Return how many grains of dust fit into a radian if none is wider than about a pixel, whatever the window size."""
        # The projection scales the tangent of an angle to half of the height of the window
        return DUST_FINENESS * 0.5 * self.get_framebuffer_size()[1] * self.world.camera_projection()[5]

    def _draw_backdrop(self) -> None:
        """Draw the dust of the asteroid belt, or the haze around the alien fleet."""
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        r, g, b = self._current_fog_color()
        flash = max(0.0, self.world.hit_flash_timer) * 1.4
        with self._backdrop_program:
            self._backdrop_program["base_color"] = (min(1.0, r + flash), g, b)
            self._backdrop_program["noise_map"] = BACKDROP_UNIT
            self._backdrop_program["grains"] = self._dust_grains()
            ahead = self.world.camera.target - self.world.camera.position
            self._backdrop_program["belt_turn"] = (1.0 - BELT_SWAY) * math.atan2(ahead.x, -ahead.z)
            self._backdrop_program["belt"] = BELT_DUST if self.world.stage == "asteroid" else 0.0
            self._backdrop_program["fleet"] = 1.0 if self.world.stage == "fleet" else 0.0
            self._backdrop_vlist.draw(gl.GL_TRIANGLES)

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
        """Draw a destroyed supply carrier or spiral falling apart into voxels that shrink away on the spot."""
        glow = UPGRADE_TINT if burst.is_upgrade else SUPPLY_TINT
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
                color[0] * 0.35 + glow[0] * 0.75,
                color[1] * 0.35 + glow[1] * 0.75,
                color[2] * 0.35 + glow[2] * 0.75,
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

    def _planet_underground(self) -> float:
        """Return how far below the surface the player is in the planet stage, from 0 above ground to 1 in the shaft."""
        return max(0.0, min(1.0, (PLANET_UNDERGROUND_ALTITUDE - self.world.player.world_pos.y) / 22.0))

    def _current_solid_environment(self) -> SolidEnvironment:
        if self.world.stage == "planet":
            return solid_environment(
                "planet",
                air=self._planet_air,
                sunlight=self._planet_sunlight,
                underground=self._planet_underground(),
            )
        return solid_environment(self.world.stage)

    def _configure_solid_program(
        self,
        *,
        fog_max: float = OBJECT_FOG_MAX,
        fog_far: float = FOG_FAR,
        clip_mode: float = 0.0,
        near_alpha: float = 1.0,
        environment: SolidEnvironment | None = None,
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
        strength = 1.0 + (DEEP_SUN - 1.0) * self._stronghold_depth
        program["sun_color"] = tuple(c * strength for c in sun_color)
        env = self._current_solid_environment() if environment is None else environment
        program["back_light"] = env.back_light
        program["sky_low"] = env.sky_low
        program["sky_high"] = env.sky_high
        program["env_low"] = env.env_low
        program["env_high"] = env.env_high
        program["env_band"] = env.env_band
        program["fill"] = 1.0
        self._configure_moon_shadows(program)
        program["rock_map"] = ROCK_TEX_UNIT
        program["rock_detail"] = 1.0
        program["flash"] = 0.0
        program["ghost"] = 0.0
        program["opacity"] = 1.0
        program["tint"] = (1.0, 1.0, 1.0)
        program["lamp"] = 1.0
        in_stronghold = self.world.stage == "stronghold"
        in_ending = self.ending_time is not None
        deep_strength = (1.0 if in_ending else SHAFT_FIGHT_LIGHT) if in_stronghold else 0.0
        program["deep_light"] = tuple(c * deep_strength for c in SHAFT_LIGHT)
        program["deep_range"] = (
            (self.world.stronghold_layers[-1].floor_y, self._deep_light_top) if in_stronghold else (0, 1)
        )
        vault = self.world.stronghold_layers[1] if in_stronghold else None
        program["shimmer"] = (SHAFT_SHIMMER if in_ending else SHAFT_FIGHT_SHIMMER) if in_stronghold else 0.0
        program["vault_light"] = VAULT_LIGHT if vault else (0.0, 0.0, 0.0)
        program["vault_range"] = (vault.floor_y, vault.ceiling_y) if vault else (0.0, 1.0)
        program["room_time"] = self.world.elapsed
        program["feed"] = 0.0
        program["gloss"] = 0.0
        program["near_light_count"] = 0
        use_dawn_fog = self.world.stage == "planet" and environment is None
        program["dawn_fog"] = 1.0 if use_dawn_fog else 0.0
        if use_dawn_fog:
            self._configure_dawn(program)
        self._configure_fog_uniforms(
            program,
            fog_on=self.fog_enabled,
            fog_max=fog_max,
            fog_far=fog_far,
            clip_mode=clip_mode,
            near_alpha=near_alpha,
        )

    def _configure_moon_shadows(self, program: pyglet.graphics.shader.ShaderProgram) -> None:
        """Let the solid or the rock program use the shadows on the moon. The other stages have none."""
        if self._moon_shadow_maps is None:
            program["shadows"] = 0.0
            return
        program["shadows"] = 2.0
        program["shadow_map"], program["shadow_map_far"] = SHADOW_UNIT, FAR_SHADOW_UNIT
        near, far = self._moon_shadow_matrices
        program["shadow_matrix"] = near
        program["shadow_texel"] = MOON_NEAR.texel
        program["shadow_far_scale"], program["shadow_far_shift"] = map_to_map(near, far)

    def _draw_moon_shadow_maps(self, scene: _Scene) -> None:
        """Draw what the sun sees of the lunar ground and of everything on and above it."""
        if self._moon_shadow_maps is None or self._moon_floor_gpu is None:
            return
        casters = [(draw.gpu, draw.model) for draw in (*scene.moon_ground, *scene.moon, *scene.solids)]
        casters += [(self._wingman_gpu, model) for model in scene.wingmen]
        casters += [(self._wingman_gpu, model) for model, _ in scene.ghost_wingmen]
        player_model = self._entering_player_model(scene.player)
        if player_model is not None:
            casters.append((self._player_gpu, player_model))
        for wreck in self.world.wrecks:
            if wreck.opacity > WRECK_SHADOW_OPACITY:
                place = Mat4.from_translation(wreck.position) @ wreck.orientation
                casters += [
                    (gpu, place @ wreck_part_matrix(wreck.sequence, part, wreck.clock, wreck.down))
                    for part, gpu in self._wreck_parts[wreck.shape][wreck.variant]
                ]
        program = self._shadow_program
        player = self.world.player
        matrices = []
        areas = zip(
            self._moon_shadow_maps,
            (MOON_NEAR, MOON_FAR),
            moon_shadow_focuses(player.world_pos, player.forward),
            strict=True,
        )
        for shadow_map, area, focus in areas:
            projection, view = area.view(LIGHT_DIR, focus)
            matrices.append(projection @ view)
            # The steeper a surface is to the sun, the farther it has to be away, or it would cast a shadow on itself
            gl.glEnable(gl.GL_POLYGON_OFFSET_FILL)
            gl.glPolygonOffset(1.5, 2.0)
            with shadow_map.drawing(), self._shadow_program:
                program["shadow_matrix"] = matrices[-1]
                program["model"] = Mat4()
                self._moon_floor_gpu.triangles.draw(gl.GL_TRIANGLES)
                for gpu, model in casters:
                    program["model"] = model
                    gpu.triangles.draw(gl.GL_TRIANGLES)
        gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)
        self._moon_shadow_matrices = (matrices[0], matrices[1])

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
                self._solid_program["fill"] = draw.fill
                self._solid_program["feed"] = 1.0 if draw.feed else 0.0
                self._solid_program["gloss"] = draw.gloss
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
                r, g, b, _ = burst.color
                self._draw_blast(burst.position, burst.blast_radius, burst.age / burst.lifetime, (r, g, b))
            self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _draw_blast(self, position: Vec3, radius: float, age: float, color: tuple[float, float, float]) -> None:
        """Draw one ball of light, whose age runs from 0 to 1, with the unlit program in use."""
        left = 1.0 - age
        radius *= 0.35 + 0.65 * (1.0 - left**3)
        r, g, b = color
        for share, whiteness, alpha in BLAST_LAYERS:
            size = radius * share
            self._unlit_program["model"] = Mat4.from_translation(position) @ Mat4.from_scale(Vec3(size, size, size))
            self._unlit_program["tint_color"] = (
                r + (1.0 - r) * whiteness,
                g + (1.0 - g) * whiteness,
                b + (0.85 - b) * whiteness,
                alpha * left**1.5,
            )
            self._blast_vlist.draw(gl.GL_TRIANGLES)

    def _turret_draw(self, turret: StationTurret) -> _SolidDraw:
        shape, foot, turned, tint = turret_placement(turret)
        return _SolidDraw(self._turret_gpus[shape], Mat4.from_translation(foot) @ turned, tint=tint)

    def _wreck_fog(self, shape: str) -> tuple[float, float]:
        """Return the fog of the live ones of a shape, into which their wrecks fade too."""
        if self.world.stage == "moon" and shape in MOON_TOWER_SHAPES:
            return MOON_TOWER_FOG
        if self.world.stage == "fleet" and shape in FLEET_GUN_SHAPES:
            return FLEET_FOG
        return self._moon_ground_fog if shape in MOON_GROUND_SHAPES else OBJECT_FOG

    @property
    def _moon_ground_fog(self) -> tuple[float, float]:
        """Return the fog over the lunar ground, which recedes for the view from high up at the start."""
        fog_max, fog_far = MOON_GROUND_FOG
        low, climb = MOON_FOG_CLIMB
        return fog_max, fog_far + climb * max(0.0, self.world.camera.position.y - low)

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
                self._solid_program["fog_max"], self._solid_program["fog_far"] = self._wreck_fog(wreck.shape)
                # Those that the player catches up with must not cover the view
                near = ((wreck.position - p.world_pos).dot(p.forward) - WRECK_NEAR[0]) / (WRECK_NEAR[1] - WRECK_NEAR[0])
                opacity = wreck.opacity * max(0.0, min(1.0, near))
                if opacity <= 0.0:
                    continue
                self._solid_program["opacity"] = opacity
                polished = wreck.shape in POLISHED_SHAPES
                self._solid_program["gloss"] = BOSS_GLOSS if polished else 0.0
                self._solid_program["fill"] = self._boss_fill if polished else 1.0
                self._solid_program["lamp"] = wreck.lamp
                self._solid_program["tint"] = wreck.tint
                place = Mat4.from_translation(wreck.position) @ wreck.orientation
                for part, gpu in self._wreck_parts[wreck.shape][wreck.variant]:
                    self._solid_program["model"] = place @ wreck_part_matrix(
                        wreck.sequence, part, wreck.clock, wreck.down
                    )
                    gpu.triangles.draw(gl.GL_TRIANGLES)
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            self._unlit_program["tint_color"] = WRECK_FLASH_COLOR
            for wreck in self.world.wrecks:
                place = Mat4.from_translation(wreck.position) @ wreck.orientation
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

    def _draw_shaft_glow(self, strength: float = 1.0) -> None:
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
                self._unlit_program["tint_color"] = (*SHAFT_GLOW_COLOR, brightness * shimmer * strength)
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

    def _replacement_entry_offset(self) -> Vec3:
        cam = self.world.camera
        back = cam.position - self.world.player.world_pos
        return back * 0.35 - cam.up * (back.length() * 0.6)

    def _draw_player_sparks(self) -> None:
        age = self.world.ship_loss_age
        if age >= SPARK_TIME:
            return
        p = self.world.player
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            self._unlit_program["model"] = Mat4()
            for i in range(36):
                t = age / SPARK_TIME + (i % 5) * 0.07
                if t >= 1.0:
                    continue
                direction = p.right * math.cos(i * 2.4) + p.up * math.sin(i * 2.4)
                path = direction * (2.0 + i % 4) + (self.world.camera.position - p.world_pos) * 0.52
                head = p.world_pos + path * t
                self._draw_line(head, head - path * (0.08 * (1 - t)), (1.0, 0.8 - t * 0.5, 0.18, 1.0))

    def _draw_player_breakup(self, model: Mat4, age: float) -> None:
        """Let the formation overtake the fragments even on turns and during a stationary boss fight."""
        back = self.world.camera.position - self.world.player.world_pos
        self._solid_program["flash"] = max(0.0, 1.0 - age / 0.1)
        variant = self.world.player_wreck_variant
        for part, gpu in self._player_parts[variant]:
            start = part.release.start if part.release else 0.0
            fraction = max(0.0, age - start) / (PLAYER_BREAKUP_TIME - start)
            place = Mat4.from_translation(back * fraction) @ model
            self._solid_program["model"] = place @ wreck_part_matrix(PLAYER_WRECK_SEQUENCES[variant], part, age)
            gpu.triangles.draw(gl.GL_TRIANGLES)

    def _entering_player_model(self, player_model: Mat4) -> Mat4 | None:
        """Place the player ship, which may still be on its way in after a loss. Return None while there is none."""
        world = self.world
        if world.ship_loss_age < PLAYER_BREAKUP_TIME or world.mission_failed:
            return None
        if world.respawn_timer > 0.0:
            t = (world.respawn_timer / (RESPAWN_TIME - PLAYER_BREAKUP_TIME)) ** 2
            return Mat4.from_translation(self._replacement_entry_offset() * t) @ player_model
        return player_model

    def _draw_squadron(self, player_model: Mat4, wingman_models: list[Mat4]) -> None:
        """Draw the player ship and the solid wingmen."""
        with self._solid_program:
            self._configure_solid_program()
            for model in wingman_models:
                self._solid_program["model"] = model
                self._wingman_gpu.triangles.draw(gl.GL_TRIANGLES)
            invuln = self.world.player.invuln_timer
            age = min(RESPAWN_TIME, self.world.ship_loss_age)
            if age < PLAYER_BREAKUP_TIME:
                self._draw_player_breakup(player_model, age)
                return
            entering_model = self._entering_player_model(player_model)
            if entering_model is None:
                return
            rate = 30.0 if self.world.respawn_protected and invuln < FAST_BLINK_TIME else 16.0
            blinking = invuln > 0.0 and int(invuln * rate) % 2 == 1
            self._solid_program["flash"] = INVULNERABLE_FLASH if blinking else 0.0
            self._solid_program["model"] = entering_model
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

    def _draw_boss_barrier(self) -> None:
        """Draw the energy barriers around the boss. The unlit program has to be in use."""
        boss = self.world.active_boss
        if boss is None or not boss.alive or not boss.has_active_barrier:
            return
        p = self.world.player
        gl.glDepthMask(gl.GL_FALSE)
        self._unlit_program["model"] = Mat4()
        if boss.kind == "moon_tower":
            # Square pyramid enclosing the unfinished lower opening & exposed pillar
            self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=0.54, fog_far=1800.0)
            gens = {g.vertex_index: g for g in boss.pods if g.pod_kind == "barrier_gen" and g.barrier_group == 0}
            if len(gens) == len(PYRAMID_BARRIER_VERTICES):
                corners = [gens[i] for i in range(len(gens))]
                self._draw_barrier(
                    [g.position for g in corners],
                    [g.alive for g in corners],
                    PYRAMID_BARRIER_FACES,
                    PYRAMID_BARRIER_EDGES,
                    TOWER_BARRIER_STYLE,
                )
        elif boss.kind == "asteroid_mining":
            # 2 independent square pyramids shielding the Mining Robot & Mass Driver
            self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
            for unit in boss.pods:
                if unit.pod_kind not in ("mining_robot", "mass_driver") or not unit.alive:
                    continue
                powered = {
                    g.vertex_index
                    for g in boss.pods
                    if g.pod_kind == "barrier_gen" and g.barrier_group == unit.barrier_group and g.alive
                }
                verts = [
                    unit.position
                    + p.right * (v.x * unit.barrier_xy)
                    + p.up * (v.y * unit.barrier_xy)
                    - p.forward * (v.z * unit.barrier_z)
                    for v in PYRAMID_BARRIER_VERTICES
                ]
                alive = [i in powered for i in range(len(verts))]
                self._draw_barrier(verts, alive, PYRAMID_BARRIER_FACES, PYRAMID_BARRIER_EDGES, BARRIER_STYLE)
        else:
            self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
            bx, by, bz = compute_barrier_basis(p.right, p.up, p.forward, boss.spin)
            verts = [
                boss.position + (bx * v.x + by * v.y + bz * v.z) * boss.barrier_radius for v in OCTAHEDRON_VERTICES
            ]
            alive = [i < len(boss.pods) and boss.pods[i].alive for i in range(len(verts))]
            self._draw_barrier(verts, alive, OCTAHEDRON_FACES, OCTAHEDRON_EDGES, BARRIER_STYLE)
        gl.glLineWidth(1.2)
        gl.glDepthMask(gl.GL_TRUE)

    def _draw_barrier(
        self,
        verts: Sequence[Vec3],
        alive: Sequence[bool],
        faces: Sequence[tuple[int, int, int]],
        edges: Sequence[tuple[int, int]],
        style: _BarrierStyle,
    ) -> None:
        """Draw one barrier whose corners are held up by generators, without the parts that have lost all of theirs."""
        flicker = 0.78 + 0.22 * math.sin(self.world.elapsed * 18.0)
        red, green, blue, alpha = style.two_corner_tint
        face_tints = {
            1: (0.72, 0.94, 1.0, style.one_corner_alpha * flicker),
            2: (red, green, blue, alpha * flicker),
            3: (0.30, 0.90, 1.0, 0.34),
        }
        for face in faces:
            tint = face_tints.get(sum(alive[i] for i in face))
            if tint is None:
                continue
            self._barrier_face_vlist.set_attribute_data(
                "position", [c for i in face for c in (verts[i].x, verts[i].y, verts[i].z)]
            )
            self._unlit_program["tint_color"] = tint
            self._barrier_face_vlist.draw(gl.GL_TRIANGLES)
        for a, b in edges:
            if alive[a] and alive[b]:
                gl.glLineWidth(style.edge_width)
                self._draw_line(verts[a], verts[b], (0.58, 0.98, 1.0, style.edge_alpha))
            elif alive[a] or alive[b]:
                gl.glLineWidth(style.broken_edge_width)
                self._draw_line(verts[a], verts[b], (0.58, 0.96, 1.0, style.broken_edge_alpha * flicker))

    def _draw_tower_strikes(self) -> None:
        """Render moon & stronghold boss lasers projected onto the player's perpendicular plane.

        Beams draw a warning/pierce circle on the plane perpendicular to travel containing the
        player, render crisp on the far side (toward the emitter), and turn translucent on the
        near side (toward the camera). On the moon stage beams also clip against walls and ground.
        """
        gl.glDepthMask(gl.GL_FALSE)
        if self.world.moon_blade_laser is not None:
            self._draw_moon_blade(self.world.moon_blade_laser)
        for strike in self.world.tower_strikes:
            if strike.age >= 0.0:
                self._draw_tower_strike(strike)
        # Warship anti-ship salvo racing past the squadron (translucent on the camera side)
        for gun_beam in self.world.fleet_gun_beams:
            beam = _Beam(gun_beam.tail, gun_beam.head, FLEET_GUN_BEAM_RADIUS, FLEET_GUN_BEAM_RADIUS * 0.42)
            self._draw_far_beam(beam, near_alpha=NEAR_BEAM_ALPHA)
            self._draw_near_beam(beam)
        gl.glDepthMask(gl.GL_TRUE)
        self._configure_fog_uniforms(self._unlit_program, fog_on=False)

    def _draw_shaft_sweep(self) -> None:
        """Draw the beams that sweep the shaft level by level, and the height of each level at the player."""
        world = self.world
        p = world.player
        gl.glDepthMask(gl.GL_FALSE)
        heights: dict[float, float | None] = {}
        for shaft_beam in world.stronghold_stage.shaft_sweep_beams():
            heights[shaft_beam.start.y] = shaft_beam.charge
            beam = _Beam(
                shaft_beam.start,
                shaft_beam.end,
                SHAFT_SWEEP_BEAM_RADIUS,
                SHAFT_SWEEP_CORE_RADIUS,
                charge=shaft_beam.charge,
            )
            self._draw_far_beam(beam)
            self._draw_near_beam(beam)
        # Where the levels cross the plane of the player, as far as they matter
        self._configure_fog_uniforms(self._unlit_program, fog_on=False)
        self._unlit_program["model"] = Mat4()
        for y, charge in heights.items():
            height = y - p.world_pos.y
            if abs(height) > SHAFT_SWEEP_GUIDE_HEIGHT:
                continue
            strength = 1.0 if charge is None else 0.25 + 0.6 * charge
            gl.glLineWidth(2.4)
            for edge in (-SHAFT_SWEEP_RADIUS, SHAFT_SWEEP_RADIUS):
                middle = p.world_pos + Vec3(0.0, height + edge, 0.0)
                side = p.right * SHAFT_SWEEP_GUIDE_WIDTH
                self._draw_line(middle - side, middle + side, (1.0, 0.30, 0.20, strength))
        gl.glLineWidth(1.2)
        gl.glDepthMask(gl.GL_TRUE)

    def _draw_row_aim_lines(self) -> None:
        """Draw where the guns in the rows beside the boss are about to fire."""
        gl.glDepthMask(gl.GL_FALSE)
        for start, charge in self.world.fleet_stage.row_aim_lines():
            self._draw_far_beam(_Beam(start, self.world.player.world_pos, 0.0, 0.0, charge=charge))
        self._configure_fog_uniforms(self._unlit_program, fog_on=False)
        gl.glLineWidth(1.2)
        gl.glDepthMask(gl.GL_TRUE)

    def _draw_crossfire(self) -> None:
        """Draw the beams along a road of the crossing, and that road at the plane of the player."""
        world = self.world
        road, charge = world.fleet_stage.crossfire_road, world.fleet_stage.crossfire_charge
        gl.glDepthMask(gl.GL_FALSE)
        for gun_beam in world.fleet_stage.crossfire_beams():
            beam = _Beam(
                gun_beam.start, gun_beam.end, CROSSFIRE_BEAM_RADIUS, CROSSFIRE_CORE_RADIUS, charge=gun_beam.charge
            )
            self._draw_far_beam(beam)
            self._draw_near_beam(beam)
        self._configure_fog_uniforms(self._unlit_program, fog_on=False)
        self._unlit_program["model"] = Mat4()
        frame = world.rail.sample(world.player.s)
        strength = 1.0 if charge is None else 0.25 + 0.6 * charge
        half, length = STATION_SPLIT_ROAD_HALF_WIDTH, STATION_RADIUS
        corners = [(-length, -half), (length, -half), (length, half), (-length, half)]
        places = [frame.to_world(*(corner if road == 0 else corner[::-1])) for corner in corners]
        self._unlit_program["tint_color"] = (1.0, 0.16, 0.12, 0.30 * strength)
        gl.glDisable(gl.GL_CULL_FACE)
        for triangle in ((0, 1, 2), (0, 2, 3)):
            points = [places[i] for i in triangle]
            self._barrier_face_vlist.set_attribute_data("position", [c for p in points for c in (p.x, p.y, p.z)])
            self._barrier_face_vlist.draw(gl.GL_TRIANGLES)
        gl.glLineWidth(2.8)
        for along, side in itertools.product((-1.0, 1.0), repeat=2):
            near, far = (along * half, side * half), (along * length, side * half)
            if road == 1:
                near, far = near[::-1], far[::-1]
            self._draw_line(frame.to_world(*near), frame.to_world(*far), (1.0, 0.30, 0.20, strength))
        gl.glLineWidth(1.2)
        gl.glDepthMask(gl.GL_TRUE)

    def _draw_moon_blade(self, blade: TowerBladeLaser) -> None:
        """Draw the continuously firing laser blade that sweeps across the player and the wingmen."""
        p = self.world.player
        geometry = compute_moon_beam_geometry(
            blade.origin,
            blade.target_pos,
            p.world_pos,
            p.forward,
            self.world.crater_ridges,
            allow_away_from_plane=blade.is_rotary,
        )
        hit = geometry.plane_hit if geometry is not None else blade.target_pos
        reaches_plane = geometry.reaches_player_plane if geometry is not None else True
        slash_boost = 1.15 if blade.is_slashing else 0.92
        beam = _Beam(
            blade.origin,
            geometry.beam_end if geometry is not None else blade.target_pos,
            0.52 * slash_boost,
            0.20 * slash_boost,
            outer_color=(1.0, 0.16, 0.14, 0.82 if blade.is_slashing else 0.70),
            core_color=(1.0, 0.96, 0.90, 0.96),
        )

        self._draw_far_beam(beam)
        if reaches_plane and hit is not None:
            # Slash trail arc and red blade circle on the plane perpendicular to travel containing the player
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            self._draw_blade_trail(blade)
            tint = (1.0, 0.30, 0.20, 1.0 if blade.is_slashing else 0.90)
            self._draw_plane_circle(hit, blade.radius, tint, 3.0 if blade.is_slashing else 2.5)
            self._draw_plane_circle(hit, 0.56, PIERCE_RING_COLOR, 2.2)
            self._draw_near_beam(beam)
        if geometry is not None and geometry.terrain_hit is not None:
            self._draw_terrain_impact(geometry.terrain_hit, alpha=0.50 if reaches_plane else 0.95, radius=1.55)

    def _draw_blade_trail(self, blade: TowerBladeLaser) -> None:
        """Draw the arc that the laser blade has cut through the plane of the player."""
        trail_len = len(blade.trail_uv)
        if trail_len < 2:  # noqa: PLR2004
            return
        frame = self.world.rail.sample(self.world.player.s)
        self._unlit_program["model"] = Mat4()
        gl.glLineWidth(2.2)
        for idx, (start, end) in enumerate(itertools.pairwise(blade.trail_uv)):
            p0 = frame.to_world(*start)
            p1 = frame.to_world(*end)
            frac = (idx + 1) / (trail_len - 1)
            self._laser_line_vlist.set_attribute_data("position", (p0.x, p0.y, p0.z, p1.x, p1.y, p1.z))
            self._unlit_program["tint_color"] = (1.0, 0.24, 0.18, 0.62 * frac * frac)
            self._laser_line_vlist.draw(gl.GL_LINES)

    def _draw_tower_strike(self, strike: TowerLaserStrike) -> None:
        """Draw an intermittent laser with its warning (moon tower, stronghold final boss and shaft wall)."""
        p = self.world.player
        on_moon = self.world.stage == "moon"
        geometry = compute_moon_beam_geometry(
            strike.origin,
            strike.target_pos,
            p.world_pos,
            p.forward,
            self.world.crater_ridges if on_moon else None,
            clip_terrain=on_moon,
        )
        hit = geometry.plane_hit if geometry is not None else strike.target_pos
        reaches_plane = geometry.reaches_player_plane if geometry is not None else True
        beam = _Beam(
            strike.origin,
            geometry.beam_end if geometry is not None else strike.target_pos,
            STRIKE_BEAM_RADIUS * strike.beam_scale,
            STRIKE_CORE_RADIUS * strike.beam_scale,
            charge=None if strike.is_firing else strike.charge_progress,
        )

        self._draw_far_beam(beam)
        if reaches_plane and hit is not None:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            self._draw_strike_circles(strike, hit)
            self._draw_near_beam(beam)
        if geometry is not None and geometry.terrain_hit is not None and strike.is_firing:
            self._draw_terrain_impact(geometry.terrain_hit, alpha=0.50 if reaches_plane else 0.95, radius=1.8)

    def _draw_strike_circles(self, strike: TowerLaserStrike, hit: Vec3) -> None:
        """Draw the red danger circle of a laser, and in it the closing ring of the warning or the pierced hole."""
        if strike.is_firing:
            self._draw_plane_circle(hit, strike.radius, (1.0, 0.30, 0.20, 1.0), 3.0)
            self._draw_plane_circle(hit, PIERCE_RING_RADIUS * strike.beam_scale, PIERCE_RING_COLOR, 2.2)
            return
        pulse = 0.72 + 0.28 * math.sin(self.world.elapsed * 20.0)
        self._draw_plane_circle(hit, strike.radius, (1.0, 0.24, 0.18, 0.95 * pulse), 2.6)
        inner_r = max(0.25, strike.radius * (1.0 - strike.charge_progress * 0.86))
        self._draw_plane_circle(hit, inner_r, (1.0, 0.78, 0.24, 0.92), 2.0)

    def _draw_plane_circle(
        self, center: Vec3, radius: float, tint: tuple[float, float, float, float], line_width: float
    ) -> None:
        """Draw a circle on the plane perpendicular to the flight of the player."""
        p = self.world.player
        self._unlit_program["model"] = build_basis_matrix(center, p.right, p.up, p.forward, Vec3(radius, radius, 1.0))
        self._unlit_program["tint_color"] = tint
        gl.glLineWidth(line_width)
        self._unit_circle_vlist.draw(gl.GL_LINES)

    def _draw_far_beam(self, beam: _Beam, near_alpha: float = 1.0) -> None:
        """Draw the half of a beam beyond the plane of the player."""
        self._configure_fog_uniforms(self._unlit_program, fog_on=False, clip_mode=1.0, near_alpha=near_alpha)
        self._draw_beam(beam)

    def _draw_near_beam(self, beam: _Beam) -> None:
        """Draw the half of a beam on the side of the camera, see-through."""
        self._configure_fog_uniforms(self._unlit_program, fog_on=False, clip_mode=-1.0, near_alpha=NEAR_BEAM_ALPHA)
        self._draw_beam(beam)

    def _draw_beam(self, beam: _Beam) -> None:
        start, end = beam.start, beam.end
        self._laser_line_vlist.set_attribute_data("position", (start.x, start.y, start.z, end.x, end.y, end.z))
        if beam.charge is not None:
            self._unlit_program["model"] = Mat4()
            self._unlit_program["tint_color"] = (1.0, 0.24, 0.20, 0.34 + 0.44 * beam.charge)
            gl.glLineWidth(1.6)
            self._laser_line_vlist.draw(gl.GL_LINES)
            return

        length = (end - start).length()
        if length > 1e-4:  # noqa: PLR2004
            forward = (end - start) * (1.0 / length)
            right, up = _perpendicular_axes(forward)
            gl.glEnable(gl.GL_CULL_FACE)
            for radius, color in ((beam.outer_r, beam.outer_color), (beam.core_r, beam.core_color)):
                self._unlit_program["model"] = build_basis_matrix(
                    start, right, up, forward, Vec3(radius, radius, length)
                )
                self._unlit_program["tint_color"] = color
                self._beam_cyl_vlist.draw(gl.GL_TRIANGLES)
            gl.glDisable(gl.GL_CULL_FACE)

        self._unlit_program["model"] = Mat4()
        gl.glLineWidth(2.6)
        self._unlit_program["tint_color"] = beam.core_color
        self._laser_line_vlist.draw(gl.GL_LINES)

    def _draw_terrain_impact(self, hit: RayHit, *, alpha: float, radius: float) -> None:
        """Draw a glowing surface-aligned ring where a tower laser terminates on a lunar wall or floor."""
        self._configure_fog_uniforms(self._unlit_program, fog_on=False)
        n = hit.normal.normalize() if hit.normal.length() > 1e-4 else Vec3(0.0, 1.0, 0.0)  # noqa: PLR2004
        right, up = _perpendicular_axes(n)
        self._unlit_program["model"] = build_basis_matrix(hit.point + n * 0.16, right, up, n, Vec3(radius, radius, 1.0))
        self._unlit_program["tint_color"] = (1.0, 0.32, 0.20, alpha)
        gl.glLineWidth(2.6)
        self._unit_circle_vlist.draw(gl.GL_LINES)

    def _update_reticle(self, projection: Mat4, view: Mat4) -> None:
        p = self.world.player
        far_pt = _project_to_screen(self.world.aim_point, projection, view, self.width, self.height)
        near_world = p.world_pos + p.aim_dir * (AIM_AHEAD_DIST * 0.45)
        near_pt = _project_to_screen(near_world, projection, view, self.width, self.height)
        if self._is_arriving:
            far_pt = near_pt = None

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

    def _prepare_opening(self) -> None:
        self._reset_movie_measurement()
        model = load_model("hex_carrier")
        groups: dict[str, list[int]] = {}
        hull_start, hull_count = model.parts["hull"]
        hull_indices = model.indices[hull_start : hull_start + hull_count]
        hull_vertices = set(hull_indices)
        minimum_z = min(model.positions[index * 3 + 2] for index in hull_vertices)
        maximum_z = max(model.positions[index * 3 + 2] for index in hull_vertices)
        hull_span = max(maximum_z - minimum_z, 1e-6)
        for offset in range(0, len(hull_indices), 3):
            triangle = hull_indices[offset : offset + 3]
            center_z = sum(model.positions[index * 3 + 2] for index in triangle) / 3
            slice_index = min(CARRIER_HULL_SLICES - 1, int(CARRIER_HULL_SLICES * (center_z - minimum_z) / hull_span))
            groups.setdefault(f"hull_{slice_index:02}", []).extend(triangle)
        for name, (start, count) in model.parts.items():
            if name != "hull":
                groups[name] = list(model.indices[start : start + count])
        self._launch_part_bounds = {name: _model_bounds(model, indices) for name, indices in groups.items()}
        self._launch_parts = {
            name: _GpuModel(pick_triangles(model, indices), self._solid_program, self._unlit_program)
            for name, indices in groups.items()
        }
        # Details of the first deck for the cuts right behind the ships
        self._catapult_gpu = self._load_solid("catapult")
        self._build_opening_part_visibility()
        self._shadow_map = _ShadowMap(SHADOW_UNIT, opening.SHADOW_MAP_SIZE)
        self._body_program = create_body_program()
        self._mars_gpu = _GpuMesh(build_mars_mesh(), self._body_program, self._unlit_program)
        self._phobos_gpu = _GpuMesh(build_phobos_mesh(), self._body_program, self._unlit_program)
        self._opening_title = self._create_title()
        self._opening_skip = pyglet.text.Label(
            "FIRE   /   SKIP", anchor_x="right", anchor_y="center", color=(172, 211, 235, 220)
        )

    def _opening_cut_index(self, t: float) -> int:
        cut_ends = (
            opening.DECK_CUT,
            opening.CHASE_CUT,
            opening.CRUISE_CUT,
            opening.SECOND_CHASE_CUT,
            opening.BOW_CUT,
            opening.DURATION,
        )
        return next((index for index, end in enumerate(cut_ends) if t < end), len(cut_ends) - 1)

    def _build_opening_part_visibility(self) -> None:
        """Precompute conservative carrier visibility for each fixed camera cut and its shadow view."""
        cut_ends = (
            opening.DECK_CUT,
            opening.CHASE_CUT,
            opening.CRUISE_CUT,
            opening.SECOND_CHASE_CUT,
            opening.BOW_CUT,
            opening.DURATION,
        )
        aspect = max(1, self.width) / max(1, self.height)
        widen = max(1.0, (4 / 3) / aspect)
        visible_by_cut: list[tuple[frozenset[str], frozenset[str]]] = []
        start = 0.0
        for end in cut_ends:
            camera_visible: set[str] = set()
            shadow_visible: set[str] = set()
            for sample in range(OPENING_CULL_SAMPLES + 1):
                t = start + (end - start) * sample / OPENING_CULL_SAMPLES
                frame = opening.launch_frame(self.world, t)
                fov = math.degrees(2 * math.atan(math.tan(math.radians(frame.fov / 2)) * widen))
                projection = Mat4.perspective_projection(aspect, 0.1, 3000.0, fov + OPENING_CULL_FOV_MARGIN)
                view = Mat4.look_at(frame.eye, frame.target, frame.up)
                shadow_projection, shadow_view = opening.shadow_view(frame)
                for name, bounds in self._launch_part_bounds.items():
                    model = frame.part(name)
                    if name not in camera_visible and _bounds_intersect_clip(projection @ view @ model, bounds):
                        camera_visible.add(name)
                    if name not in shadow_visible and _bounds_intersect_clip(
                        shadow_projection @ shadow_view @ model, bounds
                    ):
                        shadow_visible.add(name)
                if len(camera_visible) == len(self._launch_part_bounds) and len(shadow_visible) == len(
                    self._launch_part_bounds
                ):
                    break
            visible_by_cut.append((frozenset(camera_visible), frozenset(shadow_visible)))
            start = end
        self._opening_part_visibility = tuple(visible_by_cut)

    @staticmethod
    def _create_title() -> pyglet.text.Label:
        return pyglet.text.Label(
            "D - S W A R M", weight="bold", italic=True, anchor_y="center", color=(239, 248, 255, 255)
        )

    def _draw_title(self, title: pyglet.text.Label, opacity: float) -> None:
        """Draw the logo of the game where the opening shows it."""
        title.font_size = max(1, TITLE_SIZE * min(self.width / 1280, self.height / 720))
        title.x, title.y = round(self.width * TITLE_PLACE[0]), round(self.height * TITLE_PLACE[1])
        title.opacity = round(255 * opacity)
        title.draw()

    def _end_opening(self) -> None:
        if self.opening_time is None:
            return
        self.sounds.hush()
        self.opening_time = None
        for gpu in self._launch_parts.values():
            gpu.triangles.delete()
        self._launch_parts.clear()
        self._catapult_gpu.triangles.delete()
        self._launch_part_bounds.clear()
        self._opening_part_visibility = ()
        self._shadow_map.delete()
        for body in (self._mars_gpu, self._phobos_gpu):
            body.triangles.delete()
        for label in (self._opening_title, self._opening_skip):
            label.delete()

    def _draw_opening_scene(self, t: float) -> None:
        frame = opening.launch_frame(self.world, t)
        aspect = max(1, self.width) / max(1, self.height)
        # Preserve the horizontal framing on windows narrower than 4:3.
        widen = max(1.0, (4 / 3) / aspect)
        fov = math.degrees(2 * math.atan(math.tan(math.radians(frame.fov / 2)) * widen))
        shadow_matrix = self._draw_shadow_map(t, frame)
        self.projection = Mat4.perspective_projection(aspect, 0.2, 2200.0, fov)
        self.view = Mat4.look_at(frame.eye, frame.target, frame.up)
        self._draw_stars(frame.eye)
        self._draw_sun(frame.eye)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_CULL_FACE)
        self._draw_mars_and_phobos(frame.eye)
        program = self._solid_program
        with program:
            self._configure_solid_program(fog_max=0.0, environment=SPACE_ENVIRONMENT)
            program["camera_pos"] = tuple(frame.eye)
            program["light_dir"] = opening.SUN
            program["sun_color"] = opening.SUN_COLOR
            program["fill"] = opening.FILL
            program["shadows"] = 1.0
            program["shadow_map"] = SHADOW_UNIT
            program["shadow_matrix"] = shadow_matrix
            program["shadow_texel"] = 2.0 * frame.reach / opening.SHADOW_MAP_SIZE
            lights = opening.near_lights(t, frame)
            program["near_light_count"] = len(lights)
            for i, light in enumerate(lights):
                program["near_light_start"][i] = tuple(light.start)
                program["near_light_end"][i] = tuple(light.end)
                program["near_light_color"][i] = (*light.color, light.reach)
            self._draw_carrier_and_ships(t, frame)
            program["near_light_count"] = 0
        self._draw_launch_lights(t, frame)

    def _draw_opening_overlay(self, t: float) -> None:
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        self.projection = Mat4.orthogonal_projection(0, self.width, 0, self.height, -1, 1)
        self.view = Mat4()
        scale = min(self.width / 1280, self.height / 720)
        if t < opening.DECK_CUT:
            shown = opening.ease(t, 0.2, 1) * (1 - opening.ease(t, 2.7, opening.DECK_CUT))
            self._draw_title(self._opening_title, shown)
        skip = self._opening_skip
        skip.font_size = max(1, 11 * scale)
        skip.x, skip.y = self.width * 0.96, self.height * 0.065
        skip.draw()
        self._draw_blackout(opening.ease(t, opening.FADE_OUT, opening.DURATION - 0.15))

    def _reset_movie_measurement(self) -> None:
        """Start a fresh measurement window while keeping the current render scale."""
        self._movie_measure_elapsed = 0.0
        self._movie_measure_frame_time = 0.0
        self._movie_measure_samples = 0
        self._movie_fast_windows = 0

    def _record_movie_performance(self, dt: float) -> None:
        """Adjust movie resolution from one-second windows of the app's observed frame time."""
        if dt <= 0.0:
            return
        self._movie_measure_elapsed += dt
        self._movie_measure_frame_time += dt
        self._movie_measure_samples += 1
        if self._movie_measure_elapsed < MOVIE_MEASURE_INTERVAL:
            return

        average = self._movie_measure_frame_time / self._movie_measure_samples
        current = MOVIE_RENDER_SCALES.index(self._movie_render_scale)
        if average > MOVIE_SLOW_FRAME_TIME and current < len(MOVIE_RENDER_SCALES) - 1:
            self._movie_render_scale = MOVIE_RENDER_SCALES[current + 1]
            self._movie_fast_windows = 0
        elif average < MOVIE_FAST_FRAME_TIME:
            self._movie_fast_windows += 1
            if self._movie_fast_windows >= MOVIE_FAST_WINDOWS_TO_UPSCALE and current > 0:
                self._movie_render_scale = MOVIE_RENDER_SCALES[current - 1]
                self._movie_fast_windows = 0
        else:
            self._movie_fast_windows = 0

        self._movie_measure_elapsed = 0.0
        self._movie_measure_frame_time = 0.0
        self._movie_measure_samples = 0

    def _begin_movie_scene(self) -> bool:
        """Bind a scaled color/depth target for a movie scene when reduced resolution is active."""
        framebuffer_width, framebuffer_height = self.get_framebuffer_size()
        if self._movie_render_scale >= 1.0:
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
            gl.glViewport(0, 0, framebuffer_width, framebuffer_height)
            return False

        target_size = (
            max(1, round(framebuffer_width * self._movie_render_scale)),
            max(1, round(framebuffer_height * self._movie_render_scale)),
        )
        if not self._movie_framebuffer.value:
            gl.glGenFramebuffers(1, self._movie_framebuffer)
            gl.glGenTextures(1, self._movie_color_texture)
            gl.glGenRenderbuffers(1, self._movie_depth_buffer)
        if target_size != self._movie_target_size:
            self._movie_target_size = target_size
            gl.glBindTexture(gl.GL_TEXTURE_2D, self._movie_color_texture)
            gl.glTexImage2D(
                gl.GL_TEXTURE_2D,
                0,
                gl.GL_RGBA8,
                *target_size,
                0,
                gl.GL_RGBA,
                gl.GL_UNSIGNED_BYTE,
                None,
            )
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
            gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, self._movie_depth_buffer)
            gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_DEPTH_COMPONENT24, *target_size)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._movie_framebuffer)
            gl.glFramebufferTexture2D(
                gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self._movie_color_texture, 0
            )
            gl.glFramebufferRenderbuffer(
                gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_RENDERBUFFER, self._movie_depth_buffer
            )
            gl.glDrawBuffer(gl.GL_COLOR_ATTACHMENT0)
            if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
                self._movie_render_scale = MOVIE_RENDER_SCALES[0]
                self._movie_target_size = (0, 0)
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
                gl.glViewport(0, 0, framebuffer_width, framebuffer_height)
                return False

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._movie_framebuffer)
        gl.glViewport(0, 0, *target_size)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        return True

    def _finish_movie_scene(self) -> None:
        """Scale the offscreen movie scene to the window before drawing its sharp overlay."""
        framebuffer_width, framebuffer_height = self.get_framebuffer_size()
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glViewport(0, 0, framebuffer_width, framebuffer_height)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_BLEND)
        if self._movie_blit_program is None:
            vertex = pyglet.graphics.shader.Shader(
                """#version 330 core
                in vec2 position;
                out vec2 texture_position;
                void main() {
                    texture_position = position * 0.5 + 0.5;
                    gl_Position = vec4(position, 0.0, 1.0);
                }
                """,
                "vertex",
            )
            fragment = pyglet.graphics.shader.Shader(
                """#version 330 core
                uniform sampler2D movie_image;
                in vec2 texture_position;
                out vec4 frag_color;
                void main() {
                    frag_color = texture(movie_image, texture_position);
                }
                """,
                "fragment",
            )
            self._movie_blit_program = pyglet.graphics.shader.ShaderProgram(vertex, fragment)
            positions = (-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0)
            self._movie_blit_quad = self._movie_blit_program.vertex_list(6, gl.GL_TRIANGLES, position=("f", positions))
        program = self._movie_blit_program
        quad = self._movie_blit_quad
        assert program is not None and quad is not None
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._movie_color_texture)
        with program:
            program["movie_image"] = 0
            quad.draw(gl.GL_TRIANGLES)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)

    def _draw_carrier_and_ships(self, t: float, frame: opening.LaunchFrame, *, shadow: bool = False) -> None:
        program = self._solid_program
        cut = self._opening_cut_index(t)
        visible = self._opening_part_visibility[cut][shadow]
        for name, gpu in self._launch_parts.items():
            if name not in visible:
                continue
            program["model"] = frame.part(name)
            gpu.triangles.draw(gl.GL_TRIANGLES)
        if opening.rides_along(t):
            program["model"] = frame.carrier
            self._catapult_gpu.triangles.draw(gl.GL_TRIANGLES)
        for index, matrix in enumerate(frame.ships):
            program["lamp"] = 0.18 + 1.8 * opening.engine_power(t, index // opening.DECK_COUNT)
            program["model"] = matrix
            ship = self._player_gpu if index == 0 else self._wingman_gpu
            ship.triangles.draw(gl.GL_TRIANGLES)

    def _bake_tile(
        self, unit: int, size: tuple[int, int], bake_program: pyglet.graphics.shader.ShaderProgram
    ) -> gl.GLuint:
        """Draw a seamless 2D tile once at startup, and leave it bound to a texture unit of its own."""
        texture, fbo = gl.GLuint(), gl.GLuint()
        gl.glGenTextures(1, texture)
        gl.glGenFramebuffers(1, fbo)
        gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
        gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
        gl.glTexImage2D(
            gl.GL_TEXTURE_2D,
            0,
            gl.GL_RGBA8,
            *size,
            0,
            gl.GL_RGBA,
            gl.GL_UNSIGNED_BYTE,
            None,
        )
        for name, value in (
            (gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR),
            (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR),
            (gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT),
            (gl.GL_TEXTURE_WRAP_T, gl.GL_REPEAT),
        ):
            gl.glTexParameteri(gl.GL_TEXTURE_2D, name, value)

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, texture, 0)
        gl.glDrawBuffer(gl.GL_COLOR_ATTACHMENT0)
        gl.glViewport(0, 0, *size)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_BLEND)
        positions = (-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0)
        quad = bake_program.vertex_list(6, gl.GL_TRIANGLES, position=("f", positions))
        with bake_program:
            quad.draw(gl.GL_TRIANGLES)
        quad.delete()
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glDeleteFramebuffers(1, fbo)
        gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        framebuffer_width, framebuffer_height = self.get_framebuffer_size()
        gl.glViewport(0, 0, framebuffer_width, framebuffer_height)
        return texture

    def _create_puff_texture(self) -> gl.GLuint:
        """Bake the puffs of the clouds into a 3D texture once at startup."""
        texture, fbo = gl.GLuint(), gl.GLuint()
        gl.glGenTextures(1, texture)
        gl.glGenFramebuffers(1, fbo)
        gl.glActiveTexture(gl.GL_TEXTURE0 + PUFF_UNIT)
        gl.glBindTexture(gl.GL_TEXTURE_3D, texture)
        size = PUFF_TEX_SIZE
        gl.glTexImage3D(gl.GL_TEXTURE_3D, 0, gl.GL_R8, size, size, size, 0, gl.GL_RED, gl.GL_UNSIGNED_BYTE, None)
        for name, value in (
            (gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR),
            (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR),
            (gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT),
            (gl.GL_TEXTURE_WRAP_T, gl.GL_REPEAT),
            (gl.GL_TEXTURE_WRAP_R, gl.GL_REPEAT),
        ):
            gl.glTexParameteri(gl.GL_TEXTURE_3D, name, value)

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo)
        gl.glViewport(0, 0, size, size)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_BLEND)
        bake_program = create_puff_bake_program()
        positions = (-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0)
        quad = bake_program.vertex_list(6, gl.GL_TRIANGLES, position=("f", positions))
        with bake_program:
            for idx in range(size):
                gl.glFramebufferTextureLayer(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, texture, 0, idx)
                gl.glDrawBuffer(gl.GL_COLOR_ATTACHMENT0)
                bake_program["slice"] = (idx + 0.5) / size
                quad.draw(gl.GL_TRIANGLES)
        quad.delete()
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glDeleteFramebuffers(1, fbo)
        gl.glGenerateMipmap(gl.GL_TEXTURE_3D)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        framebuffer_width, framebuffer_height = self.get_framebuffer_size()
        gl.glViewport(0, 0, framebuffer_width, framebuffer_height)
        return texture

    def _create_backdrop_texture(self) -> gl.GLuint:
        """Bake the noise of the dust and haze in space into a cube map once at startup."""
        texture, fbo = gl.GLuint(), gl.GLuint()
        gl.glGenTextures(1, texture)
        gl.glGenFramebuffers(1, fbo)
        gl.glActiveTexture(gl.GL_TEXTURE0 + BACKDROP_UNIT)
        gl.glBindTexture(gl.GL_TEXTURE_CUBE_MAP, texture)
        size = BACKDROP_MAP_SIZE
        targets = [gl.GL_TEXTURE_CUBE_MAP_POSITIVE_X + idx for idx in range(len(CUBE_MAP_FACES))]
        for target in targets:
            gl.glTexImage2D(target, 0, gl.GL_RGBA16F, size, size, 0, gl.GL_RGBA, gl.GL_FLOAT, None)
        for name, value in (
            (gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR),
            (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR),
            (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE),
            (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE),
            (gl.GL_TEXTURE_WRAP_R, gl.GL_CLAMP_TO_EDGE),
        ):
            gl.glTexParameteri(gl.GL_TEXTURE_CUBE_MAP, name, value)
        gl.glEnable(gl.GL_TEXTURE_CUBE_MAP_SEAMLESS)

        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo)
        gl.glViewport(0, 0, size, size)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glDisable(gl.GL_BLEND)
        bake_program = create_backdrop_bake_program()
        positions = (-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0)
        quad = bake_program.vertex_list(6, gl.GL_TRIANGLES, position=("f", positions))
        with bake_program:
            for target, face in zip(targets, CUBE_MAP_FACES, strict=True):
                gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, target, texture, 0)
                gl.glDrawBuffer(gl.GL_COLOR_ATTACHMENT0)
                bake_program["face"] = face
                quad.draw(gl.GL_TRIANGLES)
        quad.delete()
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
        gl.glDeleteFramebuffers(1, fbo)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        framebuffer_width, framebuffer_height = self.get_framebuffer_size()
        gl.glViewport(0, 0, framebuffer_width, framebuffer_height)
        return texture

    def _draw_shadow_map(self, t: float, frame: opening.LaunchFrame) -> Mat4:
        """Draw what the sun sees into the shadow map. Return the matrix that finds a place in it."""
        projection, view = opening.shadow_view(frame)
        self.projection, self.view = projection, view
        with self._shadow_map.drawing(), self._solid_program:
            self._configure_solid_program(fog_max=0.0, environment=SPACE_ENVIRONMENT)
            self._solid_program["rock_detail"] = 0.0
            self._draw_carrier_and_ships(t, frame, shadow=True)
        return projection @ view

    def _draw_sun(self, eye: Vec3) -> None:
        """Draw the sun with its glare. Whatever is drawn later hides it."""
        self._draw_glare(eye, Vec3(*opening.SUN).normalize(), SUN_GLARE)

    def _draw_glare(
        self, eye: Vec3, away: Vec3, layers: Sequence[tuple[float, tuple[float, float, float, float]]]
    ) -> None:
        """Draw layers of light around a direction, from the outer ones to the inner ones."""
        right = away.cross(Vec3(0.0, 1.0, 0.0)).normalize()
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE)
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            # The disc is level, so that its upper side has to turn to the camera
            for radius, color in layers:
                size = Vec3(radius, radius, radius)
                self._unlit_program["model"] = build_basis_matrix(
                    eye + away * opening.BODY_DISTANCE, right, away * -1.0, right.cross(away * -1.0), scale=size
                )
                self._unlit_program["tint_color"] = color
                self._glow_disc_vlist.draw(gl.GL_TRIANGLES)
            self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
        gl.glDisable(gl.GL_BLEND)

    @property
    def _ending_flash(self) -> float:
        """Return how far the white flash has come that leads from the last fight to the ending, from 0 to 1."""
        debrief = self.world.debrief
        if not self._is_campaign or debrief is None or self.world.next_stage is not None:
            return 0.0
        return opening.ease(debrief.age, ending.FLASH_START, ending.FLASH_END)

    def _start_ending(self, slots: tuple[int, ...], results: Sequence[StageResult]) -> None:
        """Load both places of the ending, which only wingmen in the given slots have lived to see."""
        self._reset_movie_measurement()
        if self.world.stage != "stronghold":
            self._load_stage("stronghold")
        stronghold = self.world
        rooms = self._room_draws
        self._load_stage("planet")
        self._ending_worlds: dict[ending.Place, GameWorld] = {"stronghold": stronghold, "planet": self.world}
        for world in self._ending_worlds.values():
            world.hit_flash_timer = 0.0
        # The cranes are the last ones in the first room, which comes first
        crane_gpu = self._load_solid("crane")
        first = len(rooms) - len(self._build_room(stronghold.stronghold_layers[1]))
        first -= len(self._build_room(stronghold.stronghold_layers[2])) + len(CRANES)
        self._ending_cranes = [replace(draw, gpu=crane_gpu) for draw in rooms[first : first + len(CRANES)]]
        self._room_draws = rooms[:first] + rooms[first + len(CRANES) :]
        self._ending_slots = slots
        self._ending_title = self._create_title()
        self._ending_hint = pyglet.text.Label("", anchor_x="right", anchor_y="center", color=(172, 211, 235, 220))
        self._ending_result = self._create_result(results, len(slots))
        self.set_caption(APP_TITLE)
        self.ending_time = 0.0

    @staticmethod
    def _create_result(
        results: Sequence[StageResult], wingmen: int
    ) -> list[tuple[float, int, list[pyglet.text.Label]]]:
        """Return the lines of the result: height on the screen, font size, and a label for each column."""
        bright, plain, dim = (239, 248, 255, 255), (214, 226, 240, 255), (130, 160, 184, 255)
        score, destroyed = sum(result.score for result in results), sum(result.destroyed for result in results)
        lines: list[tuple[float, int, tuple[int, int, int, int], tuple[str, ...]]] = [
            (*RESULT_TOTAL, bright, ("TOTAL SCORE", f"{score:,}", f"{destroyed:,}")),
            (*RESULT_HEAD, dim, ("STAGE", "SCORE", "ENEMIES DESTROYED")),
        ]
        for row, result in enumerate(results):
            name = f"{STAGE_ORDER.index(result.stage) + 1:02}   {STAGE_TITLES[result.stage]}"
            height = RESULT_ROW[0] - RESULT_ROW_STEP * row
            lines.append((height, RESULT_ROW[1], plain, (name, f"{result.score:,}", f"{result.destroyed:,}")))
        lines.append((*RESULT_WINGMEN, bright, ("WINGMEN RETURNED", f"{wingmen} / {SQUADRON_WINGMEN}")))
        return [
            (
                height,
                size,
                [
                    pyglet.text.Label(text, anchor_x="right" if column else "left", anchor_y="center", color=color)
                    for column, text in enumerate(texts)
                ],
            )
            for height, size, color, texts in lines
        ]

    def _end_ending(self) -> None:
        if self.ending_time is None:
            return
        self.sounds.hush()
        self.ending_time = None
        self._sun_dir = Vec3(*DAWN_SUN_DIR)
        self._deep_light_top = SHAFT_LIGHT_TOP
        self._ending_cranes = []
        cells = [label for _, _, line in self._ending_result for label in line]
        for label in (self._ending_title, self._ending_hint, *cells):
            label.delete()

    def _update_ending(self, dt: float, *, fire_pressed: bool) -> None:
        """Fire skips the movie, but never the result. After that, it starts the game anew."""
        if self.ending_time is None:
            return
        end = ending.duration(self._ending_slots)
        self.ending_time += min(dt, 0.1)
        self.sounds.homeward(self.ending_time, ending.orbit_time(self._ending_slots))
        if not fire_pressed:
            return
        if ending.SKIP_GUARD <= self.ending_time < end:
            self.ending_time = end
            self.sounds.hush()
        elif self.ending_time >= end + ending.RESULT_HOLD:
            if self._movie == "ending":
                self.close()
                return
            self._load_stage(STAGE_ORDER[0])
            self._stage_results.clear()
            self._is_campaign = True
            self.opening_time = 0.0
            self._prepare_opening()

    def _draw_ending_scene(self, t: float) -> ending.EndingFrame:
        end = ending.duration(self._ending_slots)
        if t >= end:
            self._draw_result(t - end)
            return ending.ending_frame(end, self._ending_slots)
        frame = ending.ending_frame(t, self._ending_slots)
        world = self.world = self._ending_worlds[frame.place]
        world.elapsed = t
        world.camera.position, world.camera.target, world.camera.up = frame.eye, frame.target, frame.up
        world.player.world_pos = frame.eye
        self._sun_dir = frame.sun_dir
        in_stronghold = frame.place == "stronghold"
        if frame.surge is not None:
            self._deep_light_top = frame.surge + SURGE_REACH
        aspect = max(1, self.width) / max(1, self.height)
        # As in the opening, preserve the horizontal framing on narrow windows
        widen = max(1.0, (4 / 3) / aspect)
        fov = math.degrees(2 * math.atan(math.tan(math.radians(frame.fov / 2)) * widen))
        self.projection = Mat4.perspective_projection(aspect, 0.4, 2200.0 if in_stronghold else 70000.0, fov)
        self.view = Mat4.look_at(frame.eye, frame.target, frame.up)
        if not in_stronghold:
            self._draw_dawn_sky()
            self._draw_stars()
        if frame.shows_home:
            self._draw_glare(frame.eye, ending.HOME, HOME_GLARE)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_CULL_FACE)
        if in_stronghold:
            self._draw_solids(self._room_draws, fog_max=0.78, fog_far=ROOM_FOG_FAR)
            cranes = frame.cranes or [draw.model for draw in self._ending_cranes]
            falling = [replace(d, model=m) for d, m in zip(self._ending_cranes, cranes, strict=True)]
            falling += [_SolidDraw(self._cover_gpus["column"], model) for model in frame.columns]
            falling += [_SolidDraw(self._cover_gpus["tower"], model) for model in frame.towers]
            self._draw_solids(falling, fog_max=0.78, fog_far=ROOM_FOG_FAR)
            self._draw_shaft_glow(frame.glow)
            self._draw_core(frame)
        else:
            self._draw_planet_ground()
            self._draw_rocks_and_ground(_Scene(player=Mat4(), wingmen=[], ghost_wingmen=[]))
            self._draw_solids(self._energy_tower_draws)
        with self._solid_program:
            self._configure_solid_program(fog_max=0.0)
            if frame.shows_home:
                self._solid_program["light_dir"] = tuple(frame.sun_dir)
                self._solid_program["fill"] = ORBIT_FILL
            for slot, model in frame.ships:
                self._solid_program["model"] = model
                (self._wingman_gpu if slot else self._player_gpu).triangles.draw(gl.GL_TRIANGLES)
            for model, _ in frame.allies:
                self._solid_program["model"] = model
                self._wingman_gpu.triangles.draw(gl.GL_TRIANGLES)
        if not in_stronghold:
            rows = self.get_framebuffer_size()[1]
            self._draw_clouds(min(CLOUD_COARSENESS, max(1.0, rows / ENDING_CLOUD_ROWS)), fineness=1.0)
        self._draw_ending_lights(t, frame)
        return frame

    def _draw_core(self, frame: ending.EndingFrame) -> None:
        """Draw the last boss as it comes apart."""
        if frame.core is None:
            return
        sequence = WRECK_SEQUENCES["overmind"][0]
        with self._solid_program:
            self._configure_solid_program()
            self._solid_program["lamp"] = frame.core_lamp
            self._solid_program["gloss"] = BOSS_GLOSS
            self._solid_program["fill"] = self._boss_fill
            for part, gpu in self._wreck_parts["overmind"][0]:
                self._solid_program["model"] = frame.core @ wreck_part_matrix(sequence, part, frame.core_clock)
                gpu.triangles.draw(gl.GL_TRIANGLES)

    def _draw_ending_lights(self, t: float, frame: ending.EndingFrame) -> None:
        """Add the blue light that pursues the squadron, the explosions, and the exhaust."""
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE)
        gl.glDepthMask(gl.GL_FALSE)
        program = self._unlit_program
        with program:
            self._configure_fog_uniforms(program, fog_on=False)
            gl.glDisable(gl.GL_CULL_FACE)
            if frame.surge is not None:
                bottom = ending.SHAFT_FLOOR
                if frame.surge > SURGE_SHAFT_TOP:  # Down in the shaft, only its front is in sight
                    self._draw_light_column(Vec3(0.0, bottom, 0.0), frame.surge - bottom, 11.0, t)
                for i in range(SURGE_LAYERS):
                    height = frame.surge - SURGE_STEP * i
                    radius = SURGE_RADII[0] if height < SURGE_SHAFT_TOP else SURGE_RADII[1]
                    program["model"] = Mat4.from_translation(Vec3(0.0, height, 0.0)) @ Mat4.from_scale(
                        Vec3(radius, 1.0, radius)
                    )
                    program["tint_color"] = (*SHAFT_GLOW_COLOR, 0.24 - 0.015 * i)
                    self._glow_disc_vlist.draw(gl.GL_TRIANGLES)
            if frame.column > 0.0:
                foot = ending.SHAFT_MOUTH - Vec3(0.0, 30.0, 0.0)
                self._draw_light_column(foot, frame.column, 13.0, t)
                program["model"] = Mat4.from_translation(foot + Vec3(0.0, 34.0, 0.0)) @ Mat4.from_scale(
                    Vec3(95.0, 1.0, 95.0)
                )
                program["tint_color"] = (*SHAFT_GLOW_COLOR, min(0.6, 0.01 * frame.column))
                self._glow_disc_vlist.draw(gl.GL_TRIANGLES)
            self._draw_homeward_engines(frame.allies)
            length = ENDING_BURN[2] * frame.burn
            for slot, model in frame.ships:
                self._draw_exhaust(
                    model,
                    ENDING_BURN[0] + ENDING_BURN[1] * min(frame.burn, 2.0),
                    length,
                    t,
                    float(slot),
                )
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            gl.glEnable(gl.GL_CULL_FACE)
            for blast in frame.blasts:
                self._draw_blast(blast.position, blast.radius, blast.age, (1.0, 0.65, 0.22))
            program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _draw_homeward_engines(self, allies: Sequence[tuple[Mat4, float]]) -> None:
        """Draw the exhaust of the other squadrons, which are too far away for its details."""
        streaks, flashes = [], []
        for model, burn in allies:
            back = Vec3(*model[8:11])
            engine = Vec3(*model[12:15]) + back * 1.06
            tail = engine + back * (ENDING_BURN[2] * burn)
            streaks.append(Streak(tail, engine, 1.1, ENGINE_COLOR, 0.0, 0.9))
            flashes.append(Flash(engine, 0.55 + 0.2 * burn, ENGINE_COLOR, 0.8))
        self._draw_far_lights(streaks, flashes)

    def _draw_light_column(self, foot: Vec3, height: float, radius: float, t: float) -> None:
        """Draw an upright beam of blue light with the unlit program in use. It gets thinner in steps toward its tip."""
        axes = (Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), Vec3(0.0, 1.0, 0.0))
        for share, color in COLUMN_LAYERS:
            width = radius * share * (1.0 + 0.03 * math.sin(31.0 * t + 9.0 * share))
            for step in range(3):
                length = max(0.0, height - COLUMN_FADE * step / 3)
                self._unlit_program["model"] = build_basis_matrix(foot, *axes, Vec3(width, width, length))
                self._unlit_program["tint_color"] = (*color[:3], color[3] / 3)
                self._beam_cyl_vlist.draw(gl.GL_TRIANGLES)

    def _draw_ending_overlay(self, t: float, frame: ending.EndingFrame) -> None:
        """Draw the hint how to skip, and the fades."""
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        self.projection = Mat4.orthogonal_projection(0, self.width, 0, self.height, -1, 1)
        self.view = Mat4()
        if t >= ending.SKIP_GUARD:
            self._draw_ending_hint("FIRE   /   SKIP")
        self._draw_blackout(frame.white, white=True)
        self._draw_blackout(frame.black)

    def _draw_ending_hint(self, text: str, opacity: float = 1.0) -> None:
        """Tell in the corner what the fire button does."""
        hint = self._ending_hint
        if hint.text != text:
            hint.text = text
        hint.font_size = max(1, 11 * min(self.width / 1280, self.height / 720))
        hint.x, hint.y = round(self.width * 0.96), round(self.height * 0.065)
        hint.opacity = round(220 * opacity)
        hint.draw()

    def _draw_result(self, age: float) -> None:
        """Show the logo, the score, what each stage has added to it, and who has returned, among the stars."""
        self.projection = Mat4.perspective_projection(max(1, self.width) / max(1, self.height), 0.4, 2200.0, 56.0)
        self.view = Mat4.look_at(Vec3(0.0, 0.0, 0.0), ending.HOME, Vec3(0.0, 1.0, 0.0))
        self.world = self._ending_worlds["planet"]
        self.world.camera.position = ending.ORBIT_CENTER  # Of the stars, which are bright only outside of the air
        self._draw_stars(Vec3(0.0, 0.0, 0.0))
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        self.projection = Mat4.orthogonal_projection(0, self.width, 0, self.height, -1, 1)
        self.view = Mat4()
        self._draw_blackout(0.45 + 0.55 * (1 - opening.ease(age, 0.0, ending.RESULT_FADE)))
        scale = min(self.width / 1280, self.height / 720)
        self._draw_title(self._ending_title, opening.ease(age, 0.2, 1.0))
        for index, (height, size, cells) in enumerate(self._ending_result):
            start = 0.6 + RESULT_DELAY * index
            # The labels must lie on whole pixels, or their edges would be cut off
            for label, column in zip(cells, RESULT_COLUMNS, strict=False):
                label.font_size = max(1, size * scale)
                label.x, label.y = round(self.width * column), round(self.height * height)
                label.opacity = round(255 * opening.ease(age, start, start + 0.5))
                label.draw()
        self._draw_ending_hint("PRESS FIRE", opening.ease(age, ending.RESULT_HOLD, ending.RESULT_HOLD + 0.5))

    def _draw_mars_and_phobos(self, eye: Vec3) -> None:
        """Draw the bodies behind everything else but the stars."""
        program = self._body_program
        with program:
            program["camera_pos"] = tuple(eye)
            program["light_dir"] = opening.SUN
            program["shine_dir"] = tuple(opening.body_direction(opening.MARS))
            program["shine_color"] = (0.0, 0.0, 0.0)
            program["planet"] = 1.0
            program["model"] = opening.body_matrix(opening.MARS, eye, tilt=0.8, nod=0.4)
            self._mars_gpu.triangles.draw(gl.GL_TRIANGLES)
            gl.glClear(gl.GL_DEPTH_BUFFER_BIT)  # Phobos is in front, though drawn at the same distance
            program["shine_color"] = (0.035, 0.018, 0.011)
            program["planet"] = 0.0
            program["model"] = opening.body_matrix(opening.PHOBOS, eye, tilt=-0.25)
            self._phobos_gpu.triangles.draw(gl.GL_TRIANGLES)
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT)

    def _draw_blackout(self, opacity: float, *, white: bool = False) -> None:
        """Darken the whole window, or blind the audience."""
        if opacity > 0.0:
            self._blackout.color = (255, 255, 255) if white else (0, 0, 0)
            self._blackout.width, self._blackout.height = self.width, self.height
            self._blackout.opacity = round(255 * opacity)
            self._blackout.draw()

    @property
    def _is_arriving(self) -> bool:
        """Return True while the squadron flies in at the start of the first stage."""
        return self._plays_arrival and self.world.stage == "space" and self.world.elapsed < opening.ARRIVAL

    def _arrival_shift(self, index: int) -> Mat4:
        """Return how a ship is moved back while it flies in. This is only for show: the game has it in its place."""
        if not self._is_arriving:
            return Mat4()
        return Mat4.from_translation(self.world.player.forward * -opening.arrival_offset(self.world.elapsed, index))

    def _draw_plume(
        self,
        matrix: Mat4,
        radius: float,
        length: float,
        t: float = 0.0,
        phase: float = 0.0,
        tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ) -> None:
        pulse = math.sin(24.0 * t + phase)
        radius *= 1.0 + 0.045 * pulse
        length *= 1.0 + 0.075 * math.sin(18.0 * t + phase * 1.7)
        program = self._unlit_program
        program["model"] = matrix @ Mat4.from_scale(Vec3(radius, radius, length))
        program["tint_color"] = tint
        self._jet.draw(gl.GL_TRIANGLES)

    def _draw_exhaust(self, ship: Mat4, radius: float, length: float, t: float = 0.0, phase: float = 0.0) -> None:
        for side in (-1, 1):
            offset = phase + (side + 1) * 0.9
            wobble = 0.012 * math.sin(15.0 * t + offset)
            engine = ship @ Mat4.from_translation(Vec3(side * 0.295 + wobble, 0.06, 1.06))
            self._draw_plume(engine, radius * 1.7, length * 0.94, t, offset, (0.16, 0.48, 1.0, 0.30))
            self._draw_plume(engine, radius, length, t, offset)
            glow_radius = radius * (2.2 + 0.14 * math.sin(20.0 * t + offset))
            glow = engine @ Mat4.from_rotation(math.pi / 2, Vec3(1.0, 0.0, 0.0))
            self._unlit_program["model"] = glow @ Mat4.from_scale(Vec3(glow_radius, glow_radius, 1.0))
            self._unlit_program["tint_color"] = (0.10, 0.44, 1.0, 0.48)
            self._glow_disc_vlist.draw(gl.GL_TRIANGLES)
            if length > 0.2:
                front = 0.34 + 0.035 * math.sin(12.0 * t + offset)
                shock = (
                    engine
                    @ Mat4.from_translation(Vec3(0.0, 0.0, length * front))
                    @ Mat4.from_rotation(math.pi / 2, Vec3(1.0, 0.0, 0.0))
                    @ Mat4.from_scale(Vec3(radius * 0.62, radius * 0.62, 1.0))
                )
                self._unlit_program["model"] = shock
                self._unlit_program["tint_color"] = (0.48, 0.86, 1.0, 0.52)
                self._unit_circle_vlist.draw(gl.GL_LINES)

    def _draw_arrival_exhaust(self, scene: _Scene) -> None:
        """Let the engines burn until the ships have reached their places."""
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE)
        gl.glDepthMask(gl.GL_FALSE)
        elapsed = self.world.elapsed
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            for i, matrix in enumerate((scene.player, *scene.wingmen)):
                power = min(1.0, opening.arrival_offset(elapsed, i) / 12.0)
                if power > 0.0:
                    self._draw_exhaust(matrix, 0.24, power * 4.0, elapsed, float(i))
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _draw_stage_start(self) -> None:
        """Show the name of the stage. The first one also fades in from black."""
        elapsed = self.world.elapsed
        if not self._plays_arrival or elapsed >= opening.STAGE_TITLE_END:
            return
        title = self._stage_title
        text = stage_title(self.world.stage)
        if title.text != text:
            title.text = text
        title.font_size = max(1, 20 * min(self.width / 1280, self.height / 720))
        title.x, title.y = self.width / 2, self.height * 0.8
        shown = opening.ease(elapsed, 0.5, 1.2) * (1 - opening.ease(elapsed, 3.2, opening.STAGE_TITLE_END))
        title.opacity = round(255 * shown)
        title.draw()
        if self.world.stage == "space":
            self._draw_blackout(1 - opening.ease(elapsed, 0.0, opening.ARRIVAL_FADE))

    def _draw_launch_lights(self, t: float, frame: opening.LaunchFrame) -> None:
        """Add the exhaust of the ships and the wave of light running along the rails ahead of launch."""
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE)
        gl.glDepthMask(gl.GL_FALSE)
        program = self._unlit_program
        with program:
            self._configure_fog_uniforms(program, fog_on=False)

            for i in range(opening.DECK_COUNT):
                deck = frame.carrier @ Mat4.from_rotation(math.tau * i / opening.DECK_COUNT, Vec3(0, 0, 1))
                for launch in opening.LAUNCHES:
                    progress = 1 - (launch - t) / (opening.LAUNCHES[0] - opening.CHASE_CUT)
                    if 0.0 <= progress <= 1.0:
                        for side in (-1, 1):
                            spot = Vec3(side * 1.55, 16.16, 24 - opening.RAIL_LENGTH * progress)
                            self._draw_plume(deck @ Mat4.from_translation(spot), 0.23, 9, t, float(i))
            # Glare around the lamps of the coil frame that the ships just passed
            upright = Mat4.from_rotation(math.pi / 2, Vec3(1.0, 0.0, 0.0))
            for place, flash in zip(opening.COIL_FRAMES, opening.coil_flashes(t), strict=True):
                if flash > 0.0:
                    program["tint_color"] = (0.25, 0.75, 1.0, 0.75 * flash)
                    for x, y, width, height in ((0.0, 19.85, 3.6, 0.75), (-3.2, 18.0, 0.6, 1.7), (3.2, 18.0, 0.6, 1.7)):
                        place_on = Mat4.from_translation(Vec3(x, y, 24.5 - place))
                        stretch = Mat4.from_scale(Vec3(width, 1.0, height))
                        program["model"] = frame.carrier @ place_on @ upright @ stretch
                        self._glow_disc_vlist.draw(gl.GL_TRIANGLES)
            for spark in opening.launch_sparks(t):
                way = spark.head - spark.tail
                length = way.length()
                if length > 0.0:
                    ahead = way / length
                    right = ahead.cross(Vec3(0.0, 1.0, 0.0)).normalize()
                    middle = (spark.head + spark.tail) * 0.5
                    # A level disc, as the camera looks down on them
                    size = Vec3(0.05, 1.0, 0.07 + 0.6 * length)
                    program["model"] = frame.carrier @ build_basis_matrix(
                        middle, right, right.cross(ahead), ahead, scale=size
                    )
                    program["tint_color"] = (1.0, 0.35 + 0.45 * spark.heat, 0.10 + 0.5 * spark.heat**2, spark.heat)
                    self._glow_disc_vlist.draw(gl.GL_TRIANGLES)
            for i, matrix in enumerate(frame.ships):
                wave = i // opening.DECK_COUNT
                boost = opening.exhaust_boost(t, wave)
                on_rail = opening.ease(t, opening.LAUNCHES[wave], opening.CLEARS[wave])
                length = opening.engine_power(t, wave) * (0.55 + 0.6 * on_rail) + 4 * boost
                if length > 0:
                    self._draw_exhaust(matrix, 0.2 + 0.12 * boost, length * 2.1, t, float(i))
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def on_draw(self) -> None:
        self._draw_frame()
        if self._menu.paused:
            self._draw_pause()

    def _draw_pause(self) -> None:
        """Darken the frozen scene, and show the menu over it."""
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        self.projection = Mat4.orthogonal_projection(0, self.width, 0, self.height, -1, 1)
        self.view = Mat4()
        self._draw_blackout(PAUSE_DIMMING)
        scale = min(self.width / 1280, self.height / 720)
        menu = self._menu
        in_settings = menu.page == "settings"
        self._pause_title.text = "SETTINGS" if in_settings else "PAUSED"
        self._pause_hint.text = "START  /  P   TO RESUME"
        rows = [(self._pause_title, 34, 0.62), (self._pause_hint, 13, 0.32)]
        for idx, (label, item) in enumerate(zip(self._menu_labels, ITEMS[menu.page], strict=True)):
            text = item
            if item == "VOLUME":
                text = f"VOLUME  {self._volume}" + ("  (MUTED)" if self.sounds.muted else "")
            is_selected = idx == menu.selected
            label.text = f">  {text}  <" if is_selected else text
            label.color = MENU_SELECTED_COLOR if is_selected else MENU_COLOR
            rows.append((label, 20, (0.50, 0.41)[idx]))
        for label, size, height in rows:
            label.font_size = max(1, size * scale)
            label.x, label.y = round(self.width / 2), round(self.height * height)
            label.draw()
        if in_settings:
            self._draw_volume_bar(scale)

    def _draw_volume_bar(self, scale: float) -> None:
        width = VOLUME_BAR_WIDTH * scale
        for bar, share in ((self._volume_back, 1.0), (self._volume_fill, self._volume / MAX_VOLUME)):
            bar.x, bar.y = round((self.width - width) / 2), round(self.height * 0.455)
            bar.width, bar.height = width * share, max(1, round(6 * scale))
        self._volume_fill.color = MENU_COLOR if self.sounds.muted else MENU_SELECTED_COLOR
        self._volume_back.draw()
        if self._volume > 0:
            self._volume_fill.draw()

    def _draw_frame(self) -> None:
        base_bg = self._current_fog_color()
        if self.world.hit_flash_timer > 0.0:
            flash = self.world.hit_flash_timer * 1.4
            gl.glClearColor(min(1.0, base_bg[0] + flash), base_bg[1], base_bg[2], 1.0)
        else:
            gl.glClearColor(base_bg[0], base_bg[1], base_bg[2], 1.0)
        if self.opening_time is not None or self.ending_time is not None:
            gl.glClearColor(*opening.SPACE_COLOR, 1.0)
        self.clear()
        if self.opening_time is not None:
            scaled = self._begin_movie_scene()
            self._draw_opening_scene(self.opening_time)
            if scaled:
                self._finish_movie_scene()
            self._draw_opening_overlay(self.opening_time)
            return
        if self.ending_time is not None:
            if self.ending_time >= ending.duration(self._ending_slots):
                self._draw_result(self.ending_time - ending.duration(self._ending_slots))
                return
            scaled = self._begin_movie_scene()
            frame = self._draw_ending_scene(self.ending_time)
            if scaled:
                self._finish_movie_scene()
            self._draw_ending_overlay(self.ending_time, frame)
            return

        self.world.view_aspect = max(self.width, 1) / max(self.height, 1)
        projection = self.world.camera_projection()
        cam = self.world.camera
        age = min(RESPAWN_TIME, self.world.ship_loss_age)
        shake = max(0.0, 1.0 - age / 0.32) * 0.12 * math.sin(age * 96.0)
        view = Mat4.look_at(cam.position + cam.up * shake, cam.target, cam.up)
        self.projection = projection
        self.view = view

        if self.world.stage == "planet":
            self._draw_dawn_sky()
        elif self.world.stage in ("asteroid", "fleet"):
            self._draw_backdrop()

        self._draw_stars()

        # Flat-shaded + distance-fogged 3D scene
        scene = self._collect_scene()
        self._draw_moon_shadow_maps(scene)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_CULL_FACE)
        gl.glEnable(gl.GL_POLYGON_OFFSET_FILL)
        gl.glPolygonOffset(1.0, 1.0)
        self._draw_planet_ground()
        self._draw_rocks_and_ground(scene)
        self._draw_models(scene)
        if self.edges_enabled:
            self._draw_guide_lines(scene)
        if self.world.stage == "planet":
            self._draw_clouds()
        self._draw_far_fleet(scene)
        self._draw_distant_lights(scene)

        self._draw_flight_guides(scene)
        self._draw_near_halves(scene)
        self._draw_gravity_halos(scene)
        self._draw_blasts()
        self._draw_player_sparks()
        for voxel_burst in self.world.voxel_bursts:
            self._draw_voxel_burst(voxel_burst)
        if self.world.supply_carrier is not None:
            self._draw_supply_marker(self.world.supply_carrier)
        if self.world.repair_wingman is not None:
            self._draw_repair_voxels(self.world.repair_wingman)
        if scene.ghost_wingmen:
            self._draw_ghost_wingmen(scene.ghost_wingmen)

        self._draw_lasers()
        self._draw_missiles()
        self._draw_ballistic_guides()
        self._draw_shelter_tube()
        self._draw_room_sweep()
        self._draw_entry_plasma()
        self._draw_projectiles()
        if self._is_arriving:
            self._draw_arrival_exhaust(scene)
        self._draw_hud(projection, view)
        self._draw_stage_start()
        self._draw_blackout(self._ending_flash, white=True)

    def _draw_stars(self, eye: Vec3 | None = None) -> None:
        """Draw the unfogged starfield and the drifting space dust, which the stronghold hides."""
        if self.world.stage != "stronghold":
            gl.glDisable(gl.GL_DEPTH_TEST)
            gl.glPointSize(2.0)
            with self._unlit_program:
                self._configure_fog_uniforms(self._unlit_program, fog_on=False)
                self._unlit_program["model"] = Mat4.from_translation(
                    eye if eye is not None else self.world.camera.position
                )
                # The stars add their light to the sky, and fade as it brightens
                star = 1.0 - 0.45 * self._planet_air if self.world.stage == "planet" else 1.0
                if self.world.stage == "fleet":
                    star = FLEET_STARLIGHT
                self._unlit_program["tint_color"] = (star, star, star, 1.0)
                gl.glEnable(gl.GL_BLEND)
                gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE)
                self._stars_vlist.draw(gl.GL_POINTS)
                gl.glDisable(gl.GL_BLEND)
                self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)

                if eye is None and self._dust_vlist is not None:
                    gl.glPointSize(2.5)
                    self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=0.95)
                    for dust_offset in self._dust_offsets():
                        self._unlit_program["model"] = Mat4.from_translation(dust_offset)
                        self._dust_vlist.draw(gl.GL_POINTS)

    def _collect_scene(self) -> _Scene:
        """Gather what is in this frame and where, before anything of it is drawn."""
        world = self.world
        scene = _Scene(player=self._arrival_shift(0) @ self._player_model_matrix(), wingmen=[], ghost_wingmen=[])
        if world.replacement_offset is not None and world.ship_loss_age < PLAYER_BREAKUP_TIME:
            # Leave the slot, then dip below the camera before returning as the player ship.
            t = max(0.0, world.ship_loss_age - WINGMAN_DEPARTURE) / (PLAYER_BREAKUP_TIME - WINGMAN_DEPARTURE)
            p = world.player
            position = p.world_pos + world.replacement_offset.lerp(self._replacement_entry_offset(), t * t)
            scene.wingmen.append(self._wingman_model_matrix(position, p.outward_dir, t * 0.6))
        for index, wm in enumerate(world.wingmen, start=1):
            model = self._wingman_model_matrix(wm.position, wm.outward_dir, wm.bank_angle, wm.surround_weight)
            model = self._arrival_shift(index) @ model
            ghosting = world.wingman_ghosting(wm)
            if ghosting > 0.0:
                scene.ghost_wingmen.append((model, ghosting))
            else:
                scene.wingmen.append(model)
        scene.rocks = [(obs, self._obstacle_model_matrix(obs)) for obs in world.obstacles if obs.kind == "rock"]
        scene.solids = [
            _SolidDraw(
                self._beacon_gpu,
                self._beacon_model_matrix(b.position, b.spin),
                tint=LAUNCHED_BEACON_TINT if b.is_launched else (1.0, 1.0, 1.0),
                lamp=2.5 if b.is_launched else 1.0,
            )
            for b in world.beacons
            if b.alive
        ]
        scene.solids += self._energy_tower_draws
        self._collect_fleet(scene)
        (scene.fleet if world.stage == "fleet" else scene.solids).extend(self._turret_draws())
        scene.moon_ground = self._moon_plant_draws()
        if self._moon_city_gpu is not None and world.player.world_pos.z > -125.0:  # noqa: PLR2004
            scene.moon_ground.append(_SolidDraw(self._moon_city_gpu, Mat4()))
        tower_lamp = self._collect_boss(scene)
        if world.stage == "moon" and not world.moon_cleared:
            tower_model = Mat4.from_translation(world.moon_tower_base)
            scene.moon.append(_SolidDraw(self._moon_tower_gpu, tower_model, lamp=tower_lamp))
        scene.covers = [
            self._cover_draw(p) for p in (*world.cover_pillars, *world.old_pillars) if p.current_height > 0.0
        ]
        for rock in world.boss_rocks:
            if rock.alive:
                size = Vec3(rock.radius * 1.08, rock.radius * 0.94, rock.radius * 1.04)
                scene.boss_rocks.append((rock, self._meteor_model_matrix(rock.position, rock.rot_x, rock.rot_y, size)))
        scene.meteors = [
            (m, self._meteor_model_matrix(m.position, m.rot_x, m.rot_y, m.scale))
            for m in world.meteors
            if m.active and not m.passed
        ]
        self._collect_gravity_stakes(scene)
        if world.stage == "planet":
            scene.far_lights = allied_view(world.elapsed, world.player.s - world.entry_end_s, world.camera.position)
        elif world.stage == "fleet":
            far_fleet = far_fleet_view(world.elapsed, world.camera.position, world.player.forward)
            scene.far_groups, scene.far_lights = far_fleet.groups, far_fleet.lights
        for enemy in world.enemies:
            if enemy.is_visible:
                if isinstance(enemy, SpringTrap) and not (
                    SPRING_TRAP_VIEW[0] < enemy.s - world.player.s < SPRING_TRAP_VIEW[1]
                ):
                    continue
                gpu = self._solid_enemy_gpus.get(enemy.kind, self._solid_enemy_gpus["fighter"])
                model = Mat4.from_translation(enemy.position) @ enemy_orientation(enemy)
                draws = scene.moon_ground if enemy.kind in MOON_GROUND_SHAPES else scene.solids
                draws.append(_SolidDraw(gpu, model, lamp=enemy_lamp_level(enemy, world.elapsed)))
        return scene

    def _collect_gravity_stakes(self, scene: _Scene) -> None:
        """Place the devices by which the aliens steer the rocks."""
        for obs, _ in scene.rocks:
            if obs.stake_face is not None:
                model = gravity_stake_matrix(obs.position, 0.0, obs.yaw, obs.scale, obs.radius, obs.stake_face)
                scene.rock_stakes.append(_SolidDraw(self._gravity_stake_gpu, model))
        for m, _ in scene.meteors:
            model = gravity_stake_matrix(m.position, m.rot_x, m.rot_y, m.scale, m.radius, m.stake_face)
            scene.meteor_stakes.append(_SolidDraw(self._gravity_stake_gpu, model))

    def _draw_far_fleet(self, scene: _Scene) -> None:
        """Draw the far ships of the alien fleet, which are too small to need any shading."""
        if not scene.far_groups:
            return
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            for model, opacity in scene.far_groups:
                self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, opacity)
                self._unlit_program["model"] = model
                self._far_group_vlist.draw(gl.GL_TRIANGLES)
            self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
        gl.glDisable(gl.GL_BLEND)

    def _draw_distant_lights(self, scene: _Scene) -> None:
        """Draw the lights of the other squadrons on the planet, or of the craft of the far fleet."""
        if scene.far_lights is None:
            return
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE)
        gl.glDepthMask(gl.GL_FALSE)
        gl.glDisable(gl.GL_CULL_FACE)
        with self._unlit_program:
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            self._draw_far_lights(scene.far_lights.streaks, scene.far_lights.flashes)
        gl.glEnable(gl.GL_CULL_FACE)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _draw_far_lights(self, streaks: Sequence[Streak], flashes: Sequence[Flash]) -> None:
        """Draw lights that face the camera, with the unlit program in use."""
        positions, colors = build_light_triangles(streaks, flashes, self.world.camera.position, ALLIED_LIGHT_WIDTH)
        if not positions:
            return
        self._unlit_program["model"] = Mat4()
        self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
        lights = self._unlit_program.vertex_list(
            len(positions) // 3, gl.GL_TRIANGLES, position=("f", positions), color=("f", colors)
        )
        lights.draw(gl.GL_TRIANGLES)
        lights.delete()

    def _collect_fleet(self, scene: _Scene) -> None:
        """Add the ships of the fleet stage, with their hatches and the pieces of the one that splits."""
        if not self._fleet_ship_gpus:
            return
        world = self.world
        ships = world.fleet_stage.visible_station_cylinders()
        scene.fleet = [
            _SolidDraw(self._fleet_ship_gpus[c.ship_type], self._station_model_matrix(c))
            for c in (*ships, *world.fleet_stage.visible_fleet_formation())
            if not c.is_splittable
        ]
        if self._repair_pillars_gpu is not None:
            scene.fleet.extend(
                _SolidDraw(self._repair_pillars_gpu, self._station_model_matrix(c)) for c in ships if c.is_repair_ship
            )
        if self._split_wedge_gpu is not None:
            scene.split_pieces = [
                _SolidDraw(self._split_wedge_gpu, self._station_split_piece_model_matrix(p))
                for p in world.fleet_stage.visible_station_split_pieces()
            ]
        ship_by_id = {c.cylinder_id: c for c in ships}
        for hatch in world.station_hatches:
            ship = ship_by_id.get(hatch.cylinder_id)
            if ship is None:
                continue
            hinge_pos, x_axis, outward, forward_dir = compute_station_hatch_frame(ship, hatch)
            bay_mat = build_basis_matrix(hinge_pos, x_axis, outward, forward_dir)
            door_mat = bay_mat @ Mat4.from_rotation(hatch.open_angle, Vec3(0.0, 0.0, 1.0))
            bay_gpu, door_gpu = self._hatch_gpus[min(hatch.rows, 2)]
            scene.fleet += [_SolidDraw(bay_gpu, bay_mat), _SolidDraw(door_gpu, door_mat)]

    def _turret_draws(self) -> list[_SolidDraw]:
        """Return the guns on visible ships and on the ground, and those falling down the shaft."""
        ships = self.world.fleet_stage.visible_station_cylinders() if self._fleet_ship_gpus else []
        ship_by_id = {c.cylinder_id: c for c in ships}
        alive = [t for t in self.world.turrets if t.alive]
        beams = [*self.world.stronghold_stage.shaft_sweep_beams(), *self.world.fleet_stage.crossfire_beams()]
        charging = {beam.gun_id: beam.charge for beam in beams}

        def turret_draw(turret: StationTurret) -> _SolidDraw:
            draw = self._turret_draw(turret)
            if turret.has_sight:
                return replace(draw, lamp=ROW_AIM_LAMP)
            if turret.turret_id not in charging:
                return draw
            charge = charging[turret.turret_id]
            return replace(draw, lamp=1.0 + 4.0 * (1.0 if charge is None else charge))

        draws = [
            turret_draw(t)
            for t in alive
            if not t.is_heavy and not t.is_cut_turret and (t.cylinder_id == 0 or t.cylinder_id in ship_by_id)
        ]
        draws.extend(
            _SolidDraw(
                self._turret_gpus["turret"],
                build_surface_matrix(
                    gun.position,
                    gun.normal * math.cos(gun.spin) + Vec3(0.0, 1.0, 0.0) * math.sin(gun.spin),
                    scale=1.65,
                ),
            )
            for gun in self.world.falling_guns
        )
        # The guns on the cut faces come into view only when the ship splits
        draws.extend(
            turret_draw(t)
            for t in alive
            if t.cylinder_id in ship_by_id
            and (ship_by_id[t.cylinder_id].split_triggered if t.is_cut_turret else t.is_heavy)
        )
        return draws

    def _moon_plant_draws(self) -> list[_SolidDraw]:
        return [
            _SolidDraw(
                self._moon_plant_gpus[p.kind],
                Mat4.from_translation(p.position)
                @ Mat4.from_rotation(p.yaw, Vec3(0.0, 1.0, 0.0))
                @ Mat4.from_scale(Vec3(p.scale, p.scale, p.scale)),
            )
            for p in self.world.moon_plants
        ]

    def _collect_boss(self, scene: _Scene) -> float:
        """Add the boss and its parts, and return the brightness of the lamps on the lunar tower."""
        tower_lamp = 0.6  # Dim behind the barrier
        boss = self.world.active_boss
        if boss is None:
            return tower_lamp
        p = self.world.player
        if boss.kind == "asteroid_mining":  # Its asteroid is still there once the boss is destroyed
            scene.boss_asteroid = build_basis_matrix(boss.asteroid_pos, p.right, p.up, p.forward)
        if not boss.alive:
            return tower_lamp
        if boss.kind == "moon_tower":
            return self._collect_moon_tower_parts(scene, boss, tower_lamp)
        if boss.kind == "asteroid_mining":
            scene.solids += self._mining_boss_draws(boss)
        elif boss.kind == "siege_mortar":
            scene.solids += self._siege_fortress_draws(boss)
            for pod in boss.pods:
                if pod.alive:
                    gpu = self._siege_gpus["reserve" if pod.pod_kind == "reserve_mortar" else "mortar"]
                    scene.solids.append(_SolidDraw(gpu, Mat4.from_translation(pod.position), tint=worn_tint(pod)))
        elif boss.kind == "beacon_carrier":
            turned = carrier_orientation(p.right, p.up, p.forward, boss.spin, boss.radius)
            # The lamps pulse once the hull is open to attack
            lamp = self._boss_lamp(exposed=not boss.has_active_barrier)
            model = Mat4.from_translation(boss.position) @ turned
            scene.solids.append(_SolidDraw(self._beacon_carrier_gpu, model, lamp=lamp))
            scene.solids += [self._generator_draw(pod, boss) for pod in boss.pods if pod.alive]
        elif boss.kind == "hull_parasite":
            to_camera = self.world.camera.position - boss.position
            if to_camera.length() < STATION_VIS_RANGE:
                foot, turned = leech_placement(boss)
                # The lamps pulse while the boss is on the near side of the hull and can be attacked
                lamp = self._boss_lamp(exposed=boss.surface_normal.dot(to_camera) > 0.0)
                scene.solids.append(
                    _SolidDraw(self._hull_parasite_gpu, Mat4.from_translation(foot) @ turned, lamp=lamp)
                )
        else:
            scene.solids.append(self._stronghold_boss_draw(boss))
            for pod in boss.pods:
                if pod.alive:
                    turned = self.world.facing_player_orientation(pod.position)
                    model = Mat4.from_translation(pod.position) @ turned
                    scene.solids.append(
                        _SolidDraw(
                            self._boss_pod_gpu, model, tint=worn_tint(pod), gloss=BOSS_GLOSS, fill=self._boss_fill
                        )
                    )
        return tower_lamp

    def _boss_lamp(self, *, exposed: bool) -> float:
        return 2.0 + math.sin(self.world.elapsed * 8.0) if exposed else 1.0

    def _generator_draw(self, pod: BossPod, boss: DomeBoss) -> _SolidDraw:
        turned = self.world.generator_orientation(pod, boss)
        return _SolidDraw(self._barrier_gen_gpu, Mat4.from_translation(pod.position) @ turned)

    def _collect_moon_tower_parts(self, scene: _Scene, boss: DomeBoss, tower_lamp: float) -> float:
        for pod in boss.pods:
            if not pod.alive:
                continue
            spot, turned = tower_part_placement(pod)
            model = Mat4.from_translation(spot) @ turned
            if pod.pod_kind == "tower_panel":
                scene.moon.append(_SolidDraw(self._moon_tower_panel_gpu, model, tint=worn_tint(pod)))
            elif pod.pod_kind == "barrier_gen":
                model = Mat4.from_translation(spot) @ self.world.generator_orientation(pod, boss)
                scene.moon.append(_SolidDraw(self._barrier_gen_gpu, model))
            elif pod.pod_kind == "tower_pillar" and not boss.is_pod_shielded(pod):
                # Open weak points pulse. The lowest one is the pillar of the tower itself
                lamp = 2.0 + math.sin(self.world.elapsed * 7.5 + pod.barrier_group)
                if pod.barrier_group == 0:
                    tower_lamp = lamp
                else:
                    scene.moon.append(_SolidDraw(self._moon_tower_pillar_gpu, model, lamp=lamp))
            elif pod.pod_kind == "laser_cannon":
                lamp = 1.5 + 0.3 * math.sin(self.world.elapsed * 6.5 + pod.vertex_index * 1.4)
                scene.moon.append(_SolidDraw(self._moon_laser_cannon_gpu, model, tint=worn_tint(pod), lamp=lamp))
        return tower_lamp

    def _mining_boss_draws(self, boss: DomeBoss) -> list[_SolidDraw]:
        p = self.world.player
        turned = mining_orientation(p.right, p.up, p.forward)
        draws: list[_SolidDraw] = []
        for pod in boss.pods:
            if not pod.alive:
                continue
            if pod.pod_kind == "mining_robot":
                draws.append(_SolidDraw(self._mining_robot_gpu, Mat4.from_translation(pod.position) @ turned))
            elif pod.pod_kind == "mass_driver":
                # The lamps light up while the next shot charges
                lamp = 1.0 + 3.0 * boss.mass_driver_charge
                draws.append(_SolidDraw(self._mass_driver_gpu, Mat4.from_translation(pod.position) @ turned, lamp=lamp))
            else:
                draws.append(self._generator_draw(pod, boss))
        return draws

    @property
    def _tower_field_opacity(self) -> float:
        low, high = TOWER_FIELD_ALTITUDES
        return max(0.0, min(1.0, (self.world.camera.position.y - low) / (high - low)))

    def _draw_tower_field(self) -> None:
        """Draw the towers all around the shaft while the squadron is high above them."""
        opacity = self._tower_field_opacity
        if self._tower_field_gpu is None or opacity <= 0.0:
            return
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        with self._solid_program:
            self._configure_solid_program()
            self._solid_program["model"] = Mat4()
            self._solid_program["opacity"] = opacity
            self._tower_field_gpu.triangles.draw(gl.GL_TRIANGLES)
        gl.glDisable(gl.GL_BLEND)

    def _draw_planet_ground(self) -> None:
        """Draw the planet, whose ground has its own shader."""
        if self._planet_gpu is None:
            return
        eye = self.world.camera.position
        with self._ground_program:
            self._configure_dawn(self._ground_program)
            self._ground_program["sand_map"], self._ground_program["grass_map"] = SAND_UNIT, GRASS_UNIT
            self._ground_program["patch_map"] = CLOUD_UNIT
            self._ground_program["camera_pos"] = (eye.x, eye.y, eye.z)
            self._ground_program["light_dir"] = DAWN_LIGHT_DIR
            center = PLANET_SPHERE_CENTER
            self._ground_program["planet_center"] = (center.x, center.y, center.z)
            self._ground_program["fog_near"] = FOG_NEAR
            self._ground_program["fog_far"] = self._planet_fog_far
            low, high = PLANET_ORBIT_ALTITUDES
            self._ground_program["orbit"] = max(0.0, min(1.0, (eye.y - low) / (high - low)))
            self._ground_program["fog_max"] = PLANET_FOG_MAX
            self._ground_program["fog_enabled"] = 1.0 if self.fog_enabled else 0.0
            self._planet_gpu.triangles.draw(gl.GL_TRIANGLES)

    @staticmethod
    def _rock_tex_scale(scale: Vec3) -> tuple[float, float, float]:
        tile = ROCK_TILE_BASE + ROCK_TILE_PER_RADIUS * max(scale.x, scale.y, scale.z)
        return (scale.x / tile, scale.y / tile, scale.z / tile)

    def _draw_rocks_and_ground(self, scene: _Scene) -> None:
        """Draw the ground, the rocks, and the far halves of the meteors."""
        if self._grass_gpu is not None:
            with self._lit_program:
                self._lit_program["light_dir"] = self._light_dir
                self._configure_fog_uniforms(
                    self._lit_program, fog_on=self.fog_enabled, fog_max=PLANET_FOG_MAX, fog_far=self._planet_fog_far
                )
                self._lit_program["model"] = Mat4()
                self._lit_program["tint_color"] = (0.46, 0.47, 0.56, 1.0)  # The sun is always down here
                gl.glDisable(gl.GL_CULL_FACE)
                self._grass_gpu.triangles.draw(gl.GL_TRIANGLES)
                gl.glEnable(gl.GL_CULL_FACE)

        if not (
            self._moon_floor_gpu is not None
            or scene.boss_asteroid is not None
            or scene.boss_rocks
            or scene.rocks
            or scene.meteors
        ):
            return

        with self._rock_program:
            self._rock_program["light_dir"] = self._light_dir
            self._rock_program["rock_map"] = ROCK_TEX_UNIT
            self._configure_moon_shadows(self._rock_program)

            if self._moon_floor_gpu is not None:
                fog_max, fog_far = self._moon_ground_fog
                self._configure_fog_uniforms(
                    self._rock_program, fog_on=self.fog_enabled, fog_max=fog_max, fog_far=fog_far
                )
                self._rock_program["model"] = Mat4()
                self._rock_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                self._rock_program["planar_mode"] = 1.0
                inv_tile = 1.0 / MOON_FLOOR_TILE
                self._rock_program["tex_scale"] = (inv_tile, inv_tile, inv_tile)
                self._rock_program["bump_strength"] = MOON_BUMP_STRENGTH
                self._rock_program["shade_strength"] = MOON_SHADE_STRENGTH
                self._moon_floor_gpu.triangles.draw(gl.GL_TRIANGLES)

            self._rock_program["planar_mode"] = 0.0

            if scene.boss_asteroid is not None:
                self._configure_fog_uniforms(self._rock_program, fog_on=self.fog_enabled, fog_max=0.68, fog_far=440.0)
                self._rock_program["model"] = scene.boss_asteroid
                self._rock_program["tint_color"] = (0.82, 0.82, 0.82, 1.0)
                inv_tile = 1.0 / BOSS_ASTEROID_TILE
                self._rock_program["tex_scale"] = (inv_tile, inv_tile, inv_tile)
                self._rock_program["bump_strength"] = BOSS_ASTEROID_BUMP_STRENGTH
                self._rock_program["shade_strength"] = BOSS_ASTEROID_SHADE_STRENGTH
                self._boss_asteroid_gpu.triangles.draw(gl.GL_TRIANGLES)

            self._rock_program["bump_strength"] = ROCK_BUMP_STRENGTH
            self._rock_program["shade_strength"] = ROCK_SHADE_STRENGTH

            if scene.boss_rocks:
                self._configure_fog_uniforms(self._rock_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
                for rock, model in scene.boss_rocks:
                    size = Vec3(rock.radius * 1.08, rock.radius * 0.94, rock.radius * 1.04)
                    self._rock_program["model"] = model
                    self._rock_program["tex_scale"] = self._rock_tex_scale(size)
                    self._rock_program["tint_color"] = (1.18, 0.72, 0.36, 1.0) if rock.fast else (0.64, 0.50, 0.38, 1.0)
                    self._rock_gpu.triangles.draw(gl.GL_TRIANGLES)

            self._configure_fog_uniforms(self._rock_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)

            for obs, model in scene.rocks:
                self._rock_program["model"] = model
                self._rock_program["tex_scale"] = self._rock_tex_scale(obs.scale)
                tint = 0.82 if self.world.stage == "asteroid" else 1.0
                self._rock_program["tint_color"] = (
                    obs.color[0] * tint,
                    obs.color[1] * tint,
                    obs.color[2] * tint,
                    obs.color[3],
                )
                self._rock_gpu.triangles.draw(gl.GL_TRIANGLES)

            # Meteors (far half only: parts ahead of the player's plane stay solid opaque)
            if scene.meteors:
                self._configure_fog_uniforms(
                    self._rock_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX, clip_mode=1.0
                )
                for meteor, model in scene.meteors:
                    self._rock_program["model"] = model
                    self._rock_program["tex_scale"] = self._rock_tex_scale(meteor.scale)
                    tint = 0.82 if self.world.stage == "asteroid" else 1.0
                    self._rock_program["tint_color"] = (
                        meteor.color[0] * tint,
                        meteor.color[1] * tint,
                        meteor.color[2] * tint,
                        meteor.color[3],
                    )
                    self._rock_gpu.triangles.draw(gl.GL_TRIANGLES)
                self._configure_fog_uniforms(
                    self._rock_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX, clip_mode=0.0
                )

            self._rock_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)

    def _draw_models(self, scene: _Scene) -> None:
        """Draw the solid models, ships, and wrecks."""
        self._draw_solids(self._room_draws, fog_max=0.78, fog_far=ROOM_FOG_FAR)
        if self.world.stage == "stronghold":
            self._draw_roof_cover()
            self._draw_shaft_glow()
        self._draw_solids(scene.solids)
        self._draw_solids(scene.rock_stakes)
        self._draw_solids(scene.meteor_stakes, clip_mode=1.0)
        self._draw_tower_field()
        self._draw_solids(scene.fleet, fog_max=FLEET_FOG[0], fog_far=FLEET_FOG[1])
        self._draw_solids(scene.split_pieces, fog_max=1.0, fog_far=STATION_VIS_RANGE, clip_mode=1.0)
        self._draw_solids(scene.covers, fog_max=0.78, fog_far=200.0, clip_mode=1.0)
        ground_fog = self._moon_ground_fog
        self._draw_solids(scene.moon_ground, fog_max=ground_fog[0], fog_far=ground_fog[1])
        self._draw_solids(scene.moon, fog_max=MOON_TOWER_FOG[0], fog_far=MOON_TOWER_FOG[1])
        gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)
        # The ships have no edge lines, so that they need no offset
        self._draw_squadron(scene.player, scene.wingmen)
        self._draw_wrecks()

    def _draw_guide_lines(self, scene: _Scene) -> None:
        """Highlight edges with distance-fogged lines."""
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
                fog_max, fog_far = self._moon_ground_fog
                self._configure_fog_uniforms(
                    self._unlit_program, fog_on=self.fog_enabled, fog_max=fog_max, fog_far=fog_far
                )
                if self._moon_floor_gpu.edges is not None:
                    self._unlit_program["model"] = Mat4()
                    gl.glEnable(gl.GL_BLEND)
                    gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
                    self._moon_floor_gpu.edges.draw(gl.GL_LINES)
                    gl.glDisable(gl.GL_BLEND)
                self._draw_solid_guides(scene.moon_ground)
                self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=0.54, fog_far=1800.0)
                self._draw_solid_guides(scene.moon)

            if scene.covers:
                self._configure_fog_uniforms(
                    self._unlit_program, fog_on=self.fog_enabled, fog_max=0.78, fog_far=200.0, clip_mode=1.0
                )
                self._draw_solid_guides(scene.covers)

            if self._room_draws:
                self._configure_fog_uniforms(
                    self._unlit_program, fog_on=self.fog_enabled, fog_max=0.78, fog_far=ROOM_FOG_FAR
                )
                self._draw_solid_guides(self._room_draws)

            if scene.boss_asteroid is not None and self._boss_asteroid_gpu.edges is not None:
                self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=0.68, fog_far=440.0)
                self._unlit_program["model"] = scene.boss_asteroid
                self._boss_asteroid_gpu.edges.draw(gl.GL_LINES)

            if scene.boss_rocks and self._rock_gpu.edges is not None:
                self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)
                for _, model in scene.boss_rocks:
                    self._unlit_program["model"] = model
                    self._rock_gpu.edges.draw(gl.GL_LINES)

            if scene.fleet:
                self._configure_fog_uniforms(
                    self._unlit_program, fog_on=self.fog_enabled, fog_max=1.0, fog_far=STATION_VIS_RANGE
                )
                self._draw_solid_guides(scene.fleet)
            if scene.split_pieces:
                self._configure_fog_uniforms(
                    self._unlit_program,
                    fog_on=self.fog_enabled,
                    fog_max=1.0,
                    fog_far=STATION_VIS_RANGE,
                    clip_mode=1.0,
                )
                self._draw_solid_guides(scene.split_pieces)

            self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX)

            if self._rock_gpu.edges is not None:
                for _, model in scene.rocks:
                    self._unlit_program["model"] = model
                    self._rock_gpu.edges.draw(gl.GL_LINES)

            if self._rock_gpu.edges is not None and scene.meteors:
                self._configure_fog_uniforms(
                    self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX, clip_mode=1.0
                )
                for _, model in scene.meteors:
                    self._unlit_program["model"] = model
                    self._rock_gpu.edges.draw(gl.GL_LINES)
                self._configure_fog_uniforms(
                    self._unlit_program, fog_on=self.fog_enabled, fog_max=OBJECT_FOG_MAX, clip_mode=0.0
                )

            self._draw_solid_guides(scene.solids)
            if self._tower_field_gpu is not None and self._tower_field_opacity > 0.0:
                self._draw_solid_guides([_SolidDraw(self._tower_field_gpu, Mat4(), guide=self._tower_field_opacity)])

    def _draw_flight_guides(self, scene: _Scene) -> None:
        """Draw what helps to fly and aim, along with the effects of the bosses."""
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glDisable(gl.GL_CULL_FACE)

        with self._unlit_program:
            # The marks come up when the ships reach their places
            shown = (
                opening.ease(self.world.elapsed, opening.ARRIVAL - 0.8, opening.ARRIVAL) if self._is_arriving else 1.0
            )
            self._draw_lockon_circle(shown)
            if self.world.stage in ("space", "asteroid", "fleet"):
                self._draw_formation_ring(scene, shown)
            self._draw_hit_rings()
            self._draw_boss_barrier()
            if self.world.shaft_sweep is not None:
                self._draw_shaft_sweep()
            if self.world.fleet_stage.finale_ships():
                self._draw_row_aim_lines()
            if self.world.fleet_stage.crossfire_road is not None:
                self._draw_crossfire()
            if self.world.tower_strikes or self.world.moon_blade_laser is not None or self.world.fleet_gun_beams:
                self._draw_boss_beams()
            if self.shadow_enabled and self.world.stage in ("planet", "fleet", "moon", "stronghold"):
                self._draw_shadows(scene)
        gl.glDisable(gl.GL_BLEND)
        gl.glEnable(gl.GL_CULL_FACE)

    def _draw_lockon_circle(self, opacity: float = 1.0) -> None:
        """Draw the tilted 3D lock-on circle floating slightly ahead of the player craft."""
        self._configure_fog_uniforms(self._unlit_program, fog_on=False)
        self._unlit_program["model"] = self._lockon_circle_model_matrix()
        has_lock = len(self.world.locked_targets) > 0
        self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, opacity if has_lock else 0.72 * opacity)
        gl.glLineWidth(2.0 * self.scale)
        self._lockon_circle_vlist.draw(gl.GL_LINES)
        gl.glLineWidth(1.2)

    def _draw_formation_ring(self, scene: _Scene, opacity: float = 1.0) -> None:
        """Draw the ring that the squadron flies on, and where the meteors will cross its plane."""
        self._configure_fog_uniforms(self._unlit_program, fog_on=False)
        self._unlit_program["model"] = self._ring_guide_model_matrix()
        self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, opacity)
        self._ring_guide_vlist.draw(gl.GL_LINES)

        # Piloting guide lines on the circle plane tinted to match each asteroid's rocky brown hue
        if scene.meteors:
            ring_center = self.world.ring_center_world
            p_cur = self.world.player
            marker_r = 0.90
            gl.glLineWidth(1.5)
            for meteor, _ in scene.meteors:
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

    def _draw_hit_rings(self) -> None:
        """Draw the expanding rings where shots hit."""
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

    def _draw_boss_beams(self) -> None:
        """Draw the plane-projected laser circles and beams of the bosses."""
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

    def _draw_shadows(self, scene: _Scene) -> None:
        """Mark the spots under and ahead of the player on the ground."""
        shadow_hit = self.world.player.shadow_hit
        ahead_hit = self.world.player.obstacle_ahead_hit
        planet = self.world.planet
        self._configure_fog_uniforms(self._unlit_program, fog_on=self.fog_enabled, fog_max=0.45)
        p_pos = self.world.player.world_pos
        for hit, ring_tint, dashed_line, draw_ring in (
            (shadow_hit, (1.0, 1.0, 1.0, 0.72), True, False),
            (ahead_hit, (1.0, 0.45, 0.18, 0.95), False, True),
        ):
            if hit is None:
                continue
            if planet is not None and not hit.is_obstacle and planet.is_over_shaft(hit.point):
                continue
            marker_scale = max(1.1, min(3.2, 1.2 + hit.distance * 0.014))
            in_split_drum = self.world.stage == "fleet" and bool(scene.split_pieces)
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

    def _draw_gravity_halos(self, scene: _Scene) -> None:
        """Draw the hazy rings of light around the gravity stakes."""
        if not (scene.rock_stakes or scene.meteor_stakes):
            return
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE)
        gl.glDepthMask(gl.GL_FALSE)
        with self._unlit_program:
            self._unlit_program["fog_fade"] = 1.0
            for stakes, clip_mode in (
                (scene.rock_stakes, 0.0),
                (scene.meteor_stakes, 1.0),
                (scene.meteor_stakes, -1.0),
            ):
                self._configure_fog_uniforms(
                    self._unlit_program, fog_on=self.fog_enabled, clip_mode=clip_mode, near_alpha=METEOR_NEAR_ALPHA
                )
                for index, stake in enumerate(stakes):
                    self._unlit_program["model"] = stake.model
                    level = halo_level(self.world.elapsed, index * 2.4)
                    self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, level)
                    self._gravity_halo.draw(gl.GL_TRIANGLES)
            self._configure_fog_uniforms(self._unlit_program, fog_on=False)
            self._unlit_program["fog_fade"] = 0.0
            self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _draw_near_halves(self, scene: _Scene) -> None:
        """Draw the translucent halves of large things on the camera side of the player's plane."""
        if not (scene.meteors or scene.split_pieces or scene.covers):
            return
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glDepthMask(gl.GL_FALSE)
        gl.glEnable(gl.GL_POLYGON_OFFSET_FILL)
        gl.glPolygonOffset(1.0, 1.0)

        if scene.meteors:
            with self._rock_program:
                self._rock_program["light_dir"] = self._light_dir
                self._rock_program["rock_map"] = ROCK_TEX_UNIT
                self._rock_program["planar_mode"] = 0.0
                self._rock_program["bump_strength"] = ROCK_BUMP_STRENGTH
                self._rock_program["shade_strength"] = ROCK_SHADE_STRENGTH
                self._configure_fog_uniforms(
                    self._rock_program,
                    fog_on=self.fog_enabled,
                    fog_max=OBJECT_FOG_MAX,
                    clip_mode=-1.0,
                    near_alpha=METEOR_NEAR_ALPHA,
                )
                for meteor, model in scene.meteors:
                    self._rock_program["model"] = model
                    self._rock_program["tex_scale"] = self._rock_tex_scale(meteor.scale)
                    tint = 0.82 if self.world.stage == "asteroid" else 1.0
                    self._rock_program["tint_color"] = (
                        meteor.color[0] * tint,
                        meteor.color[1] * tint,
                        meteor.color[2] * tint,
                        meteor.color[3],
                    )
                    self._rock_gpu.triangles.draw(gl.GL_TRIANGLES)
        self._draw_solids(
            scene.split_pieces, fog_max=1.0, fog_far=STATION_VIS_RANGE, clip_mode=-1.0, near_alpha=SPLIT_NEAR_ALPHA
        )
        self._draw_solids(scene.covers, fog_max=0.78, clip_mode=-1.0, near_alpha=0.20)
        self._draw_solids(scene.meteor_stakes, clip_mode=-1.0, near_alpha=METEOR_NEAR_ALPHA)

        gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)

        if self.edges_enabled:
            with self._unlit_program:
                self._unlit_program["tint_color"] = (1.0, 1.0, 1.0, 1.0)
                if self._rock_gpu.edges is not None and scene.meteors:
                    self._configure_fog_uniforms(
                        self._unlit_program,
                        fog_on=self.fog_enabled,
                        fog_max=OBJECT_FOG_MAX,
                        clip_mode=-1.0,
                        near_alpha=0.38,
                    )
                    for _, model in scene.meteors:
                        self._unlit_program["model"] = model
                        self._rock_gpu.edges.draw(gl.GL_LINES)
                if scene.split_pieces:
                    self._configure_fog_uniforms(
                        self._unlit_program,
                        fog_on=self.fog_enabled,
                        fog_max=1.0,
                        fog_far=STATION_VIS_RANGE,
                        clip_mode=-1.0,
                        near_alpha=0.38,
                    )
                    self._draw_solid_guides(scene.split_pieces)

        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)

    def _draw_lasers(self) -> None:
        """Draw the instant laser beams of the player."""
        if not self.world.lasers:
            return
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

    def _draw_missiles(self) -> None:
        """Draw the homing missiles and their flames."""
        if not self.world.missiles:
            return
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

    def _draw_projectiles(self) -> None:
        """Draw the shots of the enemies and the wingmen."""
        if not self.world.projectiles:
            return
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

    def _draw_hud(self, projection: Mat4, view: Mat4) -> None:
        """Draw the 2D HUD, aim reticle, lock-on marks, and translucent edge meteor warnings."""
        self._update_reticle(projection, view)
        self._update_lockon_marks(projection, view)
        self._update_edge_warnings(projection, view)
        self._update_score_popups(projection)
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        self.projection = Mat4.orthogonal_projection(0, self.width, 0, self.height, -1, 1)
        self.view = Mat4()
        self._hud_batch.draw()
        if self.debug:
            self._debug_batch.draw()
            self._fps_display.draw()


def main(argv: Sequence[str] | None = None) -> None:
    """Launch the game from its first stage or the given one."""
    parser = argparse.ArgumentParser(description="dswarm 3D shooter")
    start = parser.add_mutually_exclusive_group()
    start.add_argument(
        "--stage",
        choices=STAGE_ORDER,
        default=None,
        help="Start directly at a stage, skipping the opening. The last stage then has no ending.",
    )
    start.add_argument("--opening", action="store_true", help="Play the opening alone, then quit. For debugging.")
    start.add_argument("--ending", action="store_true", help="Play the ending alone, then quit. For debugging.")
    parser.add_argument(
        "--wingmen",
        type=int,
        choices=range(SQUADRON_WINGMEN + 1),
        default=SQUADRON_WINGMEN,
        help="Number of wingmen left in the ending of --ending (default: %(default)s).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show the state of the game, the display settings, and the frame rate.",
    )
    parser.add_argument(
        "--volume",
        type=int,
        choices=range(101),
        default=None,
        metavar="0-100",
        help="Volume of the sound effects in percent, for this time only (default: as last set in the game, or 100).",
    )
    parser.add_argument(
        "--allow-screensaver",
        action="store_true",
        help="Do not keep the screensaver and display sleep off while the game runs.",
    )
    args = parser.parse_args(argv)
    settings_file = settings_path()
    movie: Movie | None = "opening" if args.opening else "ending" if args.ending else None
    GameWindow(
        stage=args.stage or STAGE_ORDER[0],
        play_opening=args.stage is None and movie is None,
        debug=args.debug,
        movie=movie,
        movie_wingmen=args.wingmen,
        volume=load_volume(settings_file) if args.volume is None else args.volume,
        settings_file=settings_file,
    )
    if args.allow_screensaver:
        pyglet.app.run()
        return
    # The desktop does not take the input of a gamepad for a sign of life
    with keep.presenting(on_fail="pass"):
        pyglet.app.run()


if __name__ == "__main__":
    main()
