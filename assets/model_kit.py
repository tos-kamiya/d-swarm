# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001  (Shared by Blender scripts, not a package)
"""Materials, shapes, previews, and the command line that the scripts modelling the ships and the enemies share.

Axes: +Y is forward (toward the player in most scenes) and +Z is up. The export turns them into the game's +Z forward
and +Y up, or into the -Z forward of the player's side.
"""

from __future__ import annotations

import math
import os
import sys
from itertools import pairwise, product
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[1] / "src"),
    *os.environ.get("PYTHONPATH", "").split(os.pathsep),
]
from export_model import AO_DISTANCE, export_model, toward_plus_z  # noqa: E402

from dswarm.geometry import build_detailed_rock_shape  # noqa: E402


class State:
    """What the shapes are added to at the moment."""

    collection = None
    part = None  # Name of the moving part that the shapes belong to
    stage = None  # Scene, camera, and lights of the previews


STATE = State()
M = {}  # Materials by name
LINES = []  # Guide lines of the current model

ONE = (Matrix(),)
MIRROR = (Matrix(), Matrix.Scale(-1, 4, (1, 0, 0)))
FLIP = (Matrix(), Matrix.Scale(-1, 4, (0, 0, 1)))
QUAD = tuple(a @ b for a in MIRROR for b in FLIP)


def around(count, start=0.0):
    """Return turns around the forward axis."""
    return tuple(Matrix.Rotation(math.radians(start) + math.tau * i / count, 4, "Y") for i in range(count))


def around_up(count, start=0.0):
    """Return turns around the vertical axis."""
    return tuple(Matrix.Rotation(math.radians(start) + math.tau * i / count, 4, "Z") for i in range(count))


# --- Materials ---


def make_material(name, color, *, metallic=0.0, rough=0.5, glow=0.0, coat=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Emission Color"].default_value = (*color, 1)
    bsdf.inputs["Emission Strength"].default_value = glow
    return mat


def make_palette():
    return {
        "ceramic": make_material("ceramic", (0.80, 0.79, 0.76), rough=0.32, coat=0.4),
        "armor": make_material("armor", (0.17, 0.185, 0.21), metallic=0.2, rough=0.5),
        "machine": make_material("machine", (0.075, 0.080, 0.090), metallic=0.5, rough=0.45),
        "black": make_material("black", (0.018, 0.019, 0.022), metallic=0.4, rough=0.55),
        "rock": make_material("rock", (0.27, 0.25, 0.23), rough=0.95),
        "steel": make_material("steel", (0.50, 0.52, 0.54), metallic=0.40, rough=0.42),
        "tarnish": make_material("tarnish", (0.21, 0.20, 0.19), metallic=0.35, rough=0.6),
        # Thin, soft sheet metal of the rooms, new and stained, and their floors
        "sheet": make_material("sheet", (0.36, 0.35, 0.33), metallic=0.45, rough=0.48),
        "stained": make_material("stained", (0.25, 0.225, 0.20), metallic=0.40, rough=0.58),
        "floor": make_material("floor", (0.085, 0.085, 0.095), metallic=0.1, rough=0.8),
        "lamp": make_material("lamp", (1.0, 0.09, 0.004), glow=1.7),
    }


# --- Shapes: convex blocks with flat faces ---


def link(name, bm, material):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if material == "rock":
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.materials.append(M[material])
    obj = bpy.data.objects.new(STATE.part or name, mesh)
    STATE.collection.objects.link(obj)


def hull_mesh(points):
    bm = bmesh.new()
    for p in points:
        bm.verts.new(p)
    found = bmesh.ops.convex_hull(bm, input=bm.verts)
    loose = {e for e in found["geom_interior"] + found["geom_unused"] if isinstance(e, bmesh.types.BMVert)}
    bmesh.ops.delete(bm, geom=list(loose), context="VERTS")
    bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(1), verts=bm.verts, edges=bm.edges)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def block(material, points, copies=ONE):
    """Add the convex hull of some points once per copy."""
    for matrix in copies:
        link(material, hull_mesh([matrix @ Vector(p) for p in points]), material)


def broken_block(material, points, cuts):
    """Add the convex hull of some points cut into chunks by planes, given by their normals and distances from zero."""
    link_chunks(material, lambda: hull_mesh([Vector(p) for p in points]), Vector(), cuts)


def box(material, center, size, copies=ONE):
    c, h = Vector(center), Vector(size) / 2
    corners = [c + Vector((x * h.x, y * h.y, z * h.z)) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    block(material, corners, copies)


def tube(material, start, end, r0, r1=None, *, sides=8, copies=ONE):
    a, b = Vector(start), Vector(end)
    turn = (b - a).to_track_quat("Z", "Y")
    points = []
    for center, radius in ((a, r0), (b, r0 if r1 is None else r1)):
        for i in range(sides):
            t = math.tau * (i + 0.5) / sides
            points.append(center + turn @ Vector((radius * math.cos(t), radius * math.sin(t), 0)))
    block(material, points, copies)


def cage(points, copies=ONE):
    """Add the edges of a convex hull to the guide lines: a coarse frame around a part, not its outline in detail."""
    for matrix in copies:
        bm = bmesh.new()
        for p in points:
            bm.verts.new(matrix @ Vector(p))
        bmesh.ops.convex_hull(bm, input=bm.verts)
        bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(1), verts=bm.verts, edges=bm.edges)
        LINES.extend(tuple(v.co.copy() for v in e.verts) for e in bm.edges)
        bm.free()


def strokes(points, copies=ONE, *, closed=False):
    """Add a chain of guide lines."""
    path = [*points, points[0]] if closed else points
    LINES.extend((m @ Vector(a), m @ Vector(b)) for m in copies for a, b in pairwise(path))


def octahedron(center, radius):
    c = Vector(center)
    return [c + Vector(d) * radius * s for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)) for s in (-1, 1)]


def polar(radius, degrees, y):
    t = math.radians(degrees)
    return (radius * math.cos(t), y, radius * math.sin(t))


_ROCK_SHAPES = {}


def rock_mesh(center, radius, turn, subdivisions=2):
    if subdivisions not in _ROCK_SHAPES:
        _ROCK_SHAPES[subdivisions] = build_detailed_rock_shape(subdivisions)
    rock_vertices, rock_faces = _ROCK_SHAPES[subdivisions]
    bm = bmesh.new()
    spin = Matrix.Rotation(turn, 3, Vector((0.4, 0.3, 1)).normalized())
    verts = [bm.verts.new(Vector(center) + spin @ Vector((v.x, -v.z, v.y)) * radius) for v in rock_vertices]
    for face in rock_faces:
        bm.faces.new([verts[i] for i in face])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def rock(center, radius, turn=0.0, subdivisions=2):
    """Add an asteroid of the game."""
    link("rock", rock_mesh(center, radius, turn, subdivisions=subdivisions), "rock")


def broken_rock(center, radius, cuts, turn=0.0, subdivisions=2):
    """Add an asteroid cut into chunks by planes, each given by its normal and its distance from the center."""
    link_chunks("rock", lambda: rock_mesh(center, radius, turn, subdivisions=subdivisions), Vector(center), cuts)


def link_chunks(material, make_mesh, center, cuts):
    for sides in product((1, -1), repeat=len(cuts)):
        bm = make_mesh()
        for (normal, distance), side in zip(cuts, sides, strict=True):
            across = Vector(normal).normalized()
            cut = bmesh.ops.bisect_plane(
                bm,
                geom=[*bm.verts, *bm.edges, *bm.faces],
                plane_co=center + across * distance,
                plane_no=across * side,
                clear_outer=True,
            )
            rim = [e for e in cut["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
            if rim:
                bmesh.ops.edgenet_fill(bm, edges=rim)
        if bm.faces:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            link(material, bm, material)
        else:
            bm.free()


def add_pipe(points, radius):
    """Run a dark pipe through some points, with a flange at every bend."""
    for a, b in pairwise(points):
        tube("machine", a, b, radius, sides=6)
    for p in points[1:-1]:
        box("black", p, (radius * 2.6,) * 3)


def place(build, position, scale=1.0, turn=None):
    """Add another model at some position, for previews only."""
    known, first = set(STATE.collection.objects), len(LINES)
    build()
    move = Matrix.Translation(position) @ (turn or Matrix()) @ Matrix.Scale(scale, 4)
    for obj in set(STATE.collection.objects) - known:
        obj.matrix_world = move
    LINES[first:] = [(move @ a, move @ b) for a, b in LINES[first:]]


# --- Preview renders ---


def add_guides(lines, radius, color):
    """Overlay the lines of the pilot's display."""
    guides = bpy.data.collections.new("guides")
    paint = make_material("guide", [c**2.2 for c in color], glow=1.2)
    bpy.context.scene.collection.children.link(guides)
    for a, b in lines:
        curve = bpy.data.curves.new("guide", "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = radius * 0.007
        curve.materials.append(paint)
        spline = curve.splines.new("POLY")
        spline.points.add(1)
        for point, corner in zip(spline.points, (a, b), strict=True):
            point.co = (*corner, 1)
        guides.objects.link(bpy.data.objects.new("guide", curve))
    return guides


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def setup_scene():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except TypeError:
            continue
        if any(d.type == kind for d in prefs.devices):
            for device in prefs.devices:
                device.use = device.type == kind
            scene.cycles.device = "GPU"
            break
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.resolution_x, scene.render.resolution_y = 480, 320
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.02, 0.028, 0.045, 1)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    lights = []
    for pos, energy, color, size in (
        ((-3, 4, 5), 520, (1, 0.95, 0.88), 2.0),
        ((5, 2, 1), 120, (0.55, 0.70, 1), 4),
        ((1, 3, -5), 70, (0.6, 0.75, 1), 4),
        ((2, -6, 3), 300, (1, 0.95, 0.9), 3),
    ):
        obj = bpy.data.objects.new("l", bpy.data.lights.new("l", "AREA"))
        obj.data.color = color
        scene.collection.objects.link(obj)
        lights.append((obj, Vector(pos), energy, size))
    return scene, cam, lights


VIEWS = {"hero": (-0.62, 0.95, 0.45), "front": (0, 1, 0.10), "side": (-1, 0.02, 0.06), "rear": (0.55, -0.95, 0.45)}


def render_previews(models, centers, out):
    """Render each model from some sides, and once more with its guide lines."""
    scene, cam, lights = STATE.stage
    for enemy_name, (_, size, _, _) in models.items():
        for other, (model, _, lines, _) in models.items():
            model.hide_render = other != enemy_name
            lines.hide_render = True
        center = Vector(centers.get(enemy_name, (0, 0, 0)))
        for lamp, place, power, width in lights:
            lamp.location = center + place * size / 1.8
            lamp.data.energy = power * (size / 1.8) ** 2
            lamp.data.size = width * size / 1.8
            aim(lamp, center)
        cam.data.lens = 60
        cam.data.clip_end = size * 12
        for view, direction in VIEWS.items():
            cam.location = center + Vector(direction).normalized() * size * 5.0
            aim(cam, center)
            scene.render.filepath = str(out / f"{enemy_name}_{view}.png")
            bpy.ops.render.render(write_still=True)
            if view == "hero":
                models[enemy_name][2].hide_render = False
                scene.render.filepath = str(out / f"{enemy_name}_guide.png")
                bpy.ops.render.render(write_still=True)
                models[enemy_name][2].hide_render = True


# --- Command line ---

EXPORTED = ("ceramic", "machine", "black", "rock", "steel", "tarnish", "lamp", "armor", "sheet", "stained", "floor")


def run(
    table,
    *,
    centers=None,
    preview_only=(),
    reach=None,
    rooms=(),
    keep=(),
    wrecks=None,
    preview=render_previews,
    lamps=None,
    axes=toward_plus_z,
    part_of=lambda _name, _x: "hull",
):
    """Build the models that the command line names, and render previews or export them.

    table maps names to (builder, radius that the preview has to show, color of the guide lines as displayed).
    centers tells where the previews look. reach is the distance at which surfaces darken each other, for models
    whose size makes the default too small. rooms names the models seen from the inside, which keep all their faces.
    lamps maps names of glowing materials to (color, strength), in addition to the common ones or in place of them.
    axes, part_of and keep are those of export_model. wrecks maps names of models to the builders of NAME_wreck,
    in which every block is a part of its own that keeps its hidden faces, so that the game can break them up.
    """
    mode, out_name, *only = sys.argv[sys.argv.index("--") + 1 :]
    out = Path(out_name).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.addons.get("cycles") or bpy.ops.preferences.addon_enable(module="cycles")
    M.update(make_palette())
    for name, (color, glow) in (lamps or {}).items():
        M[name] = make_material(name, color, glow=glow)
    STATE.stage = setup_scene()
    models = {}
    for name, (build, size, tone) in table.items():
        if (only and name not in only) or (mode == "export" and name in preview_only):
            continue
        STATE.collection = bpy.data.collections.new(name)
        STATE.stage[0].collection.children.link(STATE.collection)
        LINES.clear()
        build()
        count = sum(len(p.vertices) - 2 for o in STATE.collection.objects for p in o.data.polygons)
        sys.stdout.write(f"MODEL {name}: {count} triangles, {len(LINES)} lines\n")
        models[name] = (STATE.collection, size, add_guides(LINES, size, tone), [(a, b, tone) for a, b in LINES])
    if mode != "export":
        preview(models, centers or {}, out)
        return
    for name, (model, _, _, lines) in models.items():
        export_model(
            out / f"{name}.model",
            model,
            [M[n] for n in dict.fromkeys((*EXPORTED, *(lamps or {})))],
            part_of=part_of,
            axes=axes,
            lines=lines,
            reach=(reach or {}).get(name, AO_DISTANCE),
            is_room=name in rooms,
            keep=keep,
        )
        if name in (wrecks or {}):
            STATE.collection = bpy.data.collections.new(f"{name}_wreck")
            STATE.stage[0].collection.children.link(STATE.collection)
            wrecks[name]()
            export_model(
                out / f"{name}_wreck.model",
                STATE.collection,
                [M[n] for n in dict.fromkeys((*EXPORTED, *(lamps or {})))],
                axes=axes,
                part_of=lambda block_name, _x: block_name,
                reach=(reach or {}).get(name, AO_DISTANCE),
                is_room=True,
            )
