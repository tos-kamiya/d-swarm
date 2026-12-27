# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""What the player has set, kept from one start of the game to the next."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pyglet

from dswarm.menu import MAX_VOLUME

logger = logging.getLogger(__name__)


def settings_path() -> Path:
    """Return the file of the settings, in the folder that the system has for them."""
    return Path(pyglet.resource.get_settings_path("dswarm")) / "settings.json"


def load_volume(path: Path) -> int:
    """Return the saved volume in percent, or the full one if there is none that makes sense."""
    try:
        volume = json.loads(path.read_text(encoding="utf-8"))["volume"]
    except FileNotFoundError:
        return MAX_VOLUME
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("Cannot read the settings in %s", path, exc_info=True)
        return MAX_VOLUME
    if type(volume) is not int or not 0 <= volume <= MAX_VOLUME:
        logger.warning("Ignoring the volume in %s: %r", path, volume)
        return MAX_VOLUME
    return volume


def save_volume(path: Path, volume: int) -> None:
    """Save the volume in percent. The game goes on if that fails."""
    draft = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        draft.write_text(json.dumps({"volume": volume}) + "\n", encoding="utf-8")
        draft.replace(path)  # At once, so that a crash leaves no half of a file
    except OSError:
        logger.warning("Cannot save the settings in %s", path, exc_info=True)
