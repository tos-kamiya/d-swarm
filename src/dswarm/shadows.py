# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
"""What the sun sees when the depth maps are drawn from which the shadows are taken."""

from __future__ import annotations

from dataclasses import dataclass

from pyglet.math import Mat4, Vec3, Vec4


@dataclass(frozen=True, slots=True)
class ShadowArea:
    """A square area, seen from the sun, of which a shadow map is drawn."""

    reach: float  # From the middle to the sides
    depth: float  # On both sides of the middle, toward and away from the sun
    size: int  # Of the map in texels

    @property
    def texel(self) -> float:
        """Size of a texel in the world."""
        return 2.0 * self.reach / self.size

    def view(self, sun: tuple[float, float, float], focus: Vec3) -> tuple[Mat4, Mat4]:
        """Return projection and view of the sun, which sees what may cast a shadow around the focus."""
        view = Mat4.look_at(Vec3(*sun).normalize(), Vec3(0, 0, 0), Vec3(0, 1, 0))
        x, y, z, _ = view @ Vec4(*focus, 1.0)
        # Move by whole texels only, or the edges of the shadows would crawl along with the camera
        r, texel = self.reach, self.texel
        x, y = round(x / texel) * texel, round(y / texel) * texel
        return Mat4.orthogonal_projection(x - r, x + r, y - r, y + r, -z - self.depth, -z + self.depth), view


# The moon has a fine map around the squadron, and a coarse one for the city, the ridges, and the tower farther away
MOON_NEAR = ShadowArea(reach=48.0, depth=200.0, size=2048)
MOON_FAR = ShadowArea(reach=320.0, depth=420.0, size=2048)
MOON_NEAR_AHEAD = 14.0
MOON_FAR_AHEAD = 220.0


def moon_shadow_focuses(position: Vec3, forward: Vec3) -> tuple[Vec3, Vec3]:
    """Return the middle of the near and of the far area for a place and direction of flight.

    A ship and its shadow are at the same place as seen from the sun, so that the near area holds both at any height.
    """
    level = Vec3(forward.x, 0.0, forward.z)
    ahead = level.normalize() if level.length() > 1e-3 else Vec3(0.0, 0.0, -1.0)  # noqa: PLR2004
    return position + ahead * MOON_NEAR_AHEAD, Vec3(position.x, 0.0, position.z) + ahead * MOON_FAR_AHEAD


def map_to_map(source: Mat4, target: Mat4) -> tuple[Vec3, Vec3]:
    """Return scale and shift from places in one shadow map, each axis from 0 to 1, to those in another of the same sun."""
    middle, corner = Vec4(0.0, 0.0, 0.0, 1.0), Vec4(1.0, 1.0, 1.0, 1.0)
    back = ~source
    low, high = target @ back @ middle, target @ back @ corner
    scale = Vec3(high.x - low.x, high.y - low.y, high.z - low.z)
    # The middle of the source, 0.5 on each axis, is at (low + 1) / 2 in the target
    return scale, Vec3(low.x + 1.0 - scale.x, low.y + 1.0 - scale.y, low.z + 1.0 - scale.z) * 0.5
