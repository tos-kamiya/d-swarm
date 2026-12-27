# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from dswarm.settings import load_volume, save_volume

if TYPE_CHECKING:
    from pathlib import Path


def test_the_volume_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "new" / "settings.json"
    assert load_volume(path) == 100
    for volume in (35, 0):
        save_volume(path, volume)
        assert load_volume(path) == volume
    assert [p.name for p in path.parent.iterdir()] == ["settings.json"]


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"volume": 101}', '{"volume": "50"}', '{"volume": true}', "\xff"])
def test_broken_settings_are_ignored(tmp_path: Path, text: str) -> None:
    path = tmp_path / "settings.json"
    path.write_bytes(text.encode("latin-1"))
    assert load_volume(path) == 100


def test_the_game_goes_on_when_nothing_can_be_saved(tmp_path: Path) -> None:
    (tmp_path / "file").touch()
    save_volume(tmp_path / "file" / "settings.json", 50)
