# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def keep_awake() -> Iterator[MagicMock]:
    """Leave the screensaver of the desktop alone while the tests start the game."""
    with patch("dswarm.main.keep.presenting") as presenting:
        yield presenting
