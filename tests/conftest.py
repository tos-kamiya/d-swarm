# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def keep_awake() -> Iterator[MagicMock]:
    """Leave the screensaver of the desktop alone while the tests start the game."""
    with patch("dswarm.main.keep.presenting") as presenting:
        yield presenting


@pytest.fixture(autouse=True)
def settings_file(tmp_path: Path) -> Iterator[Path]:
    """Leave the settings of the player alone, too."""
    path = tmp_path / "settings.json"
    with patch("dswarm.main.settings_path", return_value=path):
        yield path
