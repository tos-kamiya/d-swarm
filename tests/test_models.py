# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math

from dswarm.models import SolidModel, build_model_voxels, load_model, parse_model


def test_ship_models_are_well_formed() -> None:
    for name in ("player", "wingman"):
        _check_model(load_model(name))


def _check_model(model: SolidModel) -> None:
    assert len(model.positions) == len(model.normals) == model.vertex_count * 3
    assert len(model.vertex_colors()) == model.vertex_count * 3
    assert len(model.vertex_surfaces()) == model.vertex_count * 4
    assert max(model.indices) < model.vertex_count
    assert len(model.indices) % 3 == 0
    for i in range(0, len(model.normals), 3):
        assert math.isclose(math.hypot(*model.normals[i : i + 3]), 1.0, abs_tol=1e-3)
    # The parts split up all triangles without gaps
    end = 0
    for first, count in sorted(model.parts.values()):
        assert first == end
        end = first + count
    assert end == len(model.indices)


def test_ship_models_face_forward_with_glowing_engines_at_the_rear() -> None:
    for name in ("player", "wingman"):
        model = load_model(name)
        engine = next(i for i, m in enumerate(model.palette) if m.name == "engine")
        assert model.palette[engine].glow > 0.0
        engine_z = [model.positions[i * 3 + 2] for i, slot in enumerate(model.slots) if slot == engine]
        assert engine_z
        assert min(engine_z) > 0.5  # The game's ships fly toward -Z
        assert min(model.positions[2::3]) < -0.9
        assert math.isclose(max(model.positions[0::3]), -min(model.positions[0::3]), abs_tol=1e-3)


def test_enemy_models_are_well_formed_and_carry_guide_lines() -> None:
    for name in (
        "fighter",
        "chain",
        "charger",
        "spiral",
        "beacon",
        "generator",
        "boss",
        "crab",
        "mining_robot",
        "mass_driver",
        "tank",
        "laser_cannon",
        "moon_tower",
    ):
        model = load_model(name)
        _check_model(model)
        assert model.line_positions
        assert len(model.line_positions) == len(model.line_colors)
        assert len(model.line_positions) % 6 == 0
        names = {model.palette[slot].name for slot in model.slots}
        assert {"ceramic", "machine", "lamp"} <= names
        assert ("rock" in names) == (name in ("beacon", "boss", "mining_robot", "mass_driver"))


def test_moon_plants_are_bare_metal_and_tower_parts_fit_their_targets() -> None:
    for name in ("refinery", "collector"):
        model = load_model(name)
        _check_model(model)
        assert model.line_positions
        names = {model.palette[slot].name for slot in model.slots}
        assert {"steel", "machine", "lamp"} <= names
        assert "ceramic" not in names
    for name, half_width, half_height in (("tower_panel", 4.05, 3.6), ("tower_pillar", 2.05, 2.65)):
        model = load_model(name)
        _check_model(model)
        assert model.line_positions
        assert math.isclose(max(model.positions[0::3]), half_width, abs_tol=0.2)
        assert math.isclose(max(model.positions[1::3]), half_height, abs_tol=0.1)
    assert min(load_model("tank").positions[1::3]) > -0.01  # Stands on the ground


def test_attacking_enemies_face_backward_with_engines_behind() -> None:
    for name in ("fighter", "chain", "charger"):
        model = load_model(name)
        lamp = next(i for i, m in enumerate(model.palette) if m.name == "lamp")
        # Enemies face +Z, against the ships of the player
        assert max(model.positions[2::3]) > 1.2
        assert min(model.positions[i * 3 + 2] for i, slot in enumerate(model.slots) if slot == lamp) < -0.8


def test_only_player_carries_missiles() -> None:
    player_missiles = [part for part in load_model("player").parts if part.startswith("missile")]
    assert len(player_missiles) == 6
    assert set(load_model("wingman").parts) == {"hull"}


def test_wingman_voxels_cover_the_model() -> None:
    model = load_model("wingman")
    size = 0.24
    voxels = build_model_voxels(model, size)
    assert 60 < len(voxels) < 400
    assert math.isclose(max(v.x for v, _ in voxels), max(model.positions[0::3]), abs_tol=size)
    assert len({color for _, color in voxels}) > 2


def test_other_files_are_rejected() -> None:
    message = ""
    try:
        parse_model(b"something else")
    except ValueError as error:
        message = str(error)
    assert "not a dswarm model" in message
