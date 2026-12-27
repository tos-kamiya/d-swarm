# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

from dswarm.main import main
from dswarm.settings import load_volume, save_volume

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock


def test_the_screensaver_stays_off_just_while_the_game_runs(keep_awake: MagicMock) -> None:
    def check() -> None:
        keep_awake.return_value.__enter__.assert_called_once()
        keep_awake.return_value.__exit__.assert_not_called()

    with patch("dswarm.main.GameWindow"), patch("pyglet.app.run", side_effect=check) as run:
        main([])
    run.assert_called_once()
    keep_awake.assert_called_once_with(on_fail="pass")
    keep_awake.return_value.__exit__.assert_called_once()


def test_the_screensaver_can_be_allowed(keep_awake: MagicMock) -> None:
    with patch("dswarm.main.GameWindow"), patch("pyglet.app.run") as run:
        main(["--allow-screensaver"])
    run.assert_called_once()
    keep_awake.assert_not_called()


def test_the_option_goes_before_the_saved_volume(settings_file: Path) -> None:
    with patch("dswarm.main.GameWindow") as window, patch("pyglet.app.run"):
        save_volume(settings_file, 70)
        main([])
        assert window.call_args.kwargs["volume"] == 70
        main(["--volume", "40"])
        assert window.call_args.kwargs["volume"] == 40
    assert load_volume(settings_file) == 70
