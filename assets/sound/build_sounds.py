# SPDX-FileCopyrightText: 2026-present Toshihiro Kamiya <kamiya@mbj.nifty.com>
#
# SPDX-License-Identifier: MIT
# ruff: noqa: INP001, RUF001  (standalone script with Japanese labels, not a package)
"""Synthesize the sound effects of the game. Needs nothing but Python.

Save all candidates and a page for listening to them:

    python3 assets/sound/build_sounds.py preview previews/sounds

Export the chosen sounds to the game:

    python3 assets/sound/build_sounds.py export src/dswarm/assets
"""

from __future__ import annotations

import argparse
import html
import math
import random
import sys
import wave
from array import array
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

RATE = 44100
PEAK = 0.89  # -1 dB
FADE_OUT = 0.004  # Seconds; no sound ends with a click

Samples = list[float]


def decay(t: float, length: float, attack: float = 0.001) -> float:
    """Return an envelope that has fallen by 60 dB after its length."""
    return min(1.0, t / attack) * math.exp(-6.9 * t / length)


def glide(start: float, end: float, length: float) -> Callable[[float], float]:
    """Return a frequency that moves evenly in pitch and then stays."""
    return lambda t: start * (end / start) ** min(1.0, t / length)


def tone(
    seconds: float,
    pitch: Callable[[float], float],
    level: Callable[[float], float],
    *,
    ratio: float = 1.0,
    bite: Callable[[float], float] = lambda _t: 0.0,
) -> Samples:
    """Return a sine, whose overtones come from a second one that modulates its phase."""
    out: Samples = []
    phase = 0.0
    for i in range(round(seconds * RATE)):
        t = i / RATE
        phase += math.tau * pitch(t) / RATE
        out.append(level(t) * math.sin(phase + bite(t) * math.sin(ratio * phase)))
    return out


def noise(
    seconds: float,
    cutoff: Callable[[float], float],
    level: Callable[[float], float],
    *,
    seed: int = 1,
    band: bool = False,
    damping: float = 1.2,
) -> Samples:
    """Return noise through a low-pass or band-pass filter with a moving cutoff."""
    rng = random.Random(seed)  # noqa: S311
    out: Samples = []
    low = mid = 0.0
    for i in range(round(seconds * RATE)):
        t = i / RATE
        g = math.tan(math.pi * min(cutoff(t), 0.45 * RATE) / RATE)
        high = (rng.uniform(-1.0, 1.0) - (damping + g) * mid - low) / (1.0 + g * (g + damping))
        band_out = g * high + mid
        mid = g * high + band_out
        low_out = g * band_out + low
        low = g * band_out + low_out
        out.append(level(t) * (band_out if band else low_out))
    return out


def ring(seconds: float, partials: Sequence[tuple[float, float, float]]) -> Samples:
    """Return struck metal or glass: partials of a frequency, a level, and a length."""
    return mix(*[(0.0, a, tone(seconds, lambda _t, f=f: f, lambda t, d=d: decay(t, d))) for f, a, d in partials])


def mix(*layers: tuple[float, float, Samples]) -> Samples:
    """Add layers of a start time, a level, and samples."""
    starts = [round(start * RATE) for start, _, _ in layers]
    out = [0.0] * max(at + len(samples) for at, (_, _, samples) in zip(starts, layers, strict=True))
    for at, (_, gain, samples) in zip(starts, layers, strict=True):
        for i, value in enumerate(samples, at):
            out[i] += gain * value
    return out


def drive(samples: Samples, amount: float) -> Samples:
    """Saturate the samples, which makes them denser and rougher."""
    return [math.tanh(amount * value) for value in samples]


def finish(samples: Samples) -> Samples:
    """Take out the constant part, fade the end, and bring the peak to the common level."""
    out: Samples = []
    before = value = 0.0
    for sample in samples:  # High-pass at about 25 Hz
        value = 0.9964 * (value + sample - before)
        before = sample
        out.append(value)
    fade = round(FADE_OUT * RATE)
    for i in range(min(fade, len(out))):
        out[-1 - i] *= i / fade
    peak = max(map(abs, out))
    return [PEAK * value / peak for value in out]


# The laser: a rush of noise. A shot is longer than the time to the next one, so that they flow together


def _thin(samples: Samples, cutoff: float) -> Samples:
    """Take out what is below the cutoff, twice for a steeper slope."""
    keep = 1.0 / (1.0 + math.tau * cutoff / RATE)
    for _ in range(2):
        out: Samples = []
        before = value = 0.0
        for sample in samples:
            value = keep * (value + sample - before)
            before = sample
            out.append(value)
        samples = out
    return samples


def _jet(seed: int, bands: Sequence[tuple[float, float, float]], depth: float) -> Samples:
    """Return a jet of hot gas: bands of a pitch, a level, and a length, each with a turbulence of its own."""
    rng = random.Random(seed)  # noqa: S311
    layers: list[tuple[float, float, Samples]] = []
    for i, (pitch, gain, length) in enumerate(bands):
        surge = _wander(0.3, 70.0 + 45.0 * i, depth, rng)

        def level(t: float, length: float = length, surge: Callable[[float], float] = surge) -> float:
            return min(1.0, t / 0.003) * max(0.0, 1.0 - t / length) ** 1.5 * surge(t)

        band = noise(length, lambda _t, f=pitch: f, level, seed=rng.randrange(9999), band=True, damping=0.5)
        layers.append((0.0, gain, band))
    return mix(*layers)


def _plasma(seed: int = 40) -> Samples:
    """Jet of plasma: steady, dense rush."""
    jet = _jet(seed, ((2600, 0.5, 0.3), (4300, 0.9, 0.3), (6400, 1.0, 0.28), (9200, 0.7, 0.2)), 0.35)
    return _thin(drive(finish(jet), 2.2), 1800)


def laser_o(seed: int = 40) -> Samples:
    """Snap of a discharge that opens the air, and the rush behind it."""
    snap = mix((0.0, 1.0, click(3400, 0.012, seed)), (0.002, 0.7, click(6800, 0.008, seed + 50)))
    return mix((0.0, 0.9, finish(snap)), (0.003, 0.7, finish(_plasma(seed))))


# Lock-on: a dry blip, always at the same pitch, as a row of up to six must not become a melody


def click(pitch: float, length: float, seed: int = 20) -> Samples:
    """Return a dry click around a pitch."""
    return noise(1.5 * length, lambda _t: pitch, lambda t: decay(t, length, 0.0003), seed=seed, band=True, damping=0.35)


def _blip(pitch: float, seconds: float, bite: float) -> Samples:
    """Return a tone that starts and stops at once instead of ringing out."""
    return tone(
        seconds, lambda _t: pitch, lambda t: min(1.0, t / 0.001, (seconds - t) / 0.004), ratio=2.0, bite=lambda _t: bite
    )


def lock_g() -> Samples:
    """Plain blip."""
    return _blip(2000, 0.045, 0.0)


# Missiles leaving the ship: the latch that lets go of them. The game launches all missiles of a salvo in the same
# frame, so that a salvo is a sound of its own


def _clack(weight: float, contacts: int, seed: int) -> Samples:
    """Return two hard parts that hit each other several times within milliseconds.

    All of it is noise in broad bands. Clear partials would have a pitch, and sound like a xylophone.
    """
    rng = random.Random(seed)  # noqa: S311
    layers: list[tuple[float, float, Samples]] = []
    at = 0.0
    for i in range(contacts):
        length, center = rng.uniform(0.004, 0.009), rng.uniform(2200, 5200)
        edge = noise(
            1.4 * length,
            lambda _t, f=center: f,
            lambda t, d=length: decay(t, d, 0.0002),
            seed=rng.randrange(9999),
            band=True,
            damping=0.9,
        )
        layers.append((at, 1.3 * 0.72**i * rng.uniform(0.7, 1.0), edge))
        at += rng.uniform(0.0008, 0.0035)
    for pitch, gain, length in ((420, 1.5, 0.04), (900, 1.3, 0.032), (1700, 1.0, 0.022)):
        body = noise(
            1.3 * length,
            lambda _t, f=pitch: f,
            lambda t, d=length: decay(t, d, 0.0004),
            seed=rng.randrange(9999),
            band=True,
            damping=1.1,
        )
        layers.append((0.0, weight * gain, body))
    layers.append((0.0, 0.5 * weight, _soften(finish(_shock(0.003)), 1200)))
    return finish(drive(mix(*layers), 2.0))


def _in_a_row(latch: Samples, count: int) -> Samples:
    """Return one latch for each missile, all alike, so that they are easy to count."""
    return mix(*[(0.06 * i, 1.0, latch) for i in range(count)])


def missile_u(count: int = 1) -> Samples:
    """Bolt that slides back and hits its stop."""
    slide = noise(0.024, lambda _t: 3100, lambda t: 0.3 + 0.7 * t / 0.024, seed=124, band=True, damping=0.8)
    parts = mix((0.0, 0.4, _clack(0.3, 2, 125)), (0.003, 0.22, finish(slide)), (0.027, 1.0, _clack(1.1, 5, 126)))
    return _in_a_row(parts, count)


def _cut_short(samples: Samples, seconds: float) -> Samples:
    """Return the start of a sound, faded out evenly."""
    count = round(seconds * RATE)
    return [value * (1.0 - i / count) for i, value in enumerate(samples[:count])]


# In vacuum, the ship may confirm a kill instead


def kill_c() -> Samples:
    """Low click."""
    return click(850, 0.03, 22)


# Shots that a barrier stops


def shield_b() -> Samples:
    """Hard surface."""
    metal = ring(0.06, [(3100, 1.0, 0.05), (4730, 0.6, 0.03)])
    return mix((0.0, 0.6, metal), (0.0, 1.0, click(2600, 0.012, 70)))


# The instruments warn


def alarm_a() -> Samples:
    """Two low buzzes."""
    return mix(*[(at, 1.0, _blip(420, 0.11, 2.2)) for at in (0.0, 0.17)])


# Explosions after the way real ones arise: a shock wave with its echoes, turbulent noise whose bands die away one by
# one, crackling debris, and a diffuse tail. Neither a tone nor a moving filter, both of which sound electronic


def _wander(seconds: float, rate: float, depth: float, rng: random.Random) -> Callable[[float], float]:
    """Return a level that changes at random around one, as turbulence does."""
    points = [max(0.0, 1.0 + depth * rng.gauss(0.0, 1.0)) for _ in range(int(seconds * rate) + 3)]

    def level(t: float) -> float:
        i = int(t * rate)
        u = t * rate - i
        u *= u * (3.0 - 2.0 * u)
        return points[i] + (points[i + 1] - points[i]) * u

    return level


def _shock(length: float) -> Samples:
    """Return a blast wave after Friedlander: an instant rise in pressure that swings below zero as it falls."""
    return [
        (1.0 - 4.0 * t) * math.exp(-4.0 * t)
        for t in (i / (4.0 * length * RATE) for i in range(round(8 * length * RATE)))
    ]


def _soften(samples: Samples, cutoff: float) -> Samples:
    """Take out what is above the cutoff, as distance does."""
    share = 1.0 - math.exp(-math.tau * cutoff / RATE)
    first = second = 0.0
    out: Samples = []
    for sample in samples:
        first += share * (sample - first)
        second += share * (first - second)
        out.append(second)
    return out


def _diffuse(samples: Samples, seconds: float, level: float, rng: random.Random) -> Samples:
    """Add a tail of many faint echoes, the later the duller."""
    layers = [(0.0, 1.0, samples)]
    for part, cutoff in enumerate((1800.0, 900.0, 450.0)):
        dull = _soften(samples, cutoff)
        for _ in range(36):
            at = seconds * (part + rng.random()) / 3.0
            layers.append((0.015 + at, level * rng.choice((-1.0, 1.0)) * math.exp(-4.0 * at / seconds), dull))
    return mix(*layers)


def explosion(seconds: float, *, size: float, debris: float, seed: int) -> Samples:
    """Return an explosion. A large size makes it deeper and slower, and debris adds what rains down after it."""
    rng = random.Random(seed)  # noqa: S311
    layers: list[tuple[float, float, Samples]] = [(0.0, 1.6, _shock(0.004 * size))]
    layers += [
        (rng.uniform(0.006, 0.09) * size, rng.uniform(0.2, 0.8), _shock(rng.uniform(0.003, 0.009) * size))
        for _ in range(7)
    ]
    # Pitch, level, damping, and share of the whole time of each band of the fire ball
    bands = ((55, 5.0, 1.0), (130, 3.4, 0.8), (300, 2.2, 0.55), (750, 1.5, 0.34), (1900, 1.0, 0.18), (4800, 0.7, 0.09))
    for i, (pitch, gain, share) in enumerate(bands):
        length = 1.6 * seconds * share
        surge = _wander(seconds, 14.0 + 9.0 * i, 0.45, rng)

        def level(
            t: float, length: float = length, surge: Callable[[float], float] = surge, rise: float = 0.012 / (i + 1)
        ) -> float:
            return min(1.0, t / rise) * math.exp(-5.0 * t / length) * surge(t)

        band = noise(
            min(seconds, length), lambda _t, f=pitch / size: f, level, seed=rng.randrange(9999), band=True, damping=1.6
        )
        layers.append((0.0, gain, band))
    for _ in range(round(90 * debris)):
        at = 0.05 + 0.75 * seconds * rng.random() ** 1.8
        piece = click(rng.uniform(500, 4200) / size, rng.uniform(0.002, 0.012), rng.randrange(9999))
        layers.append((at, 1.6 * rng.random() ** 2 * (1.0 - at / seconds), piece))
    whole = mix(*layers)
    peak = max(map(abs, whole))
    dense = drive([v / peak for v in whole], 3.0)
    return [v * min(1.0, 4.0 * (1.0 - i / len(dense))) for i, v in enumerate(dense)]


def loss_g() -> Samples:
    """Near and heavy, with debris."""
    rng = random.Random(90)  # noqa: S311
    return _diffuse(explosion(1.8, size=1.0, debris=1.0, seed=91), 1.2, 0.09, rng)


def blast_d() -> Samples:
    """A little nearer, with crackling debris."""
    rng = random.Random(95)  # noqa: S311
    return _soften(_diffuse(explosion(0.9, size=0.7, debris=0.8, seed=96), 0.6, 0.08, rng), 3200)


def boom_b() -> Samples:
    """Large, slow, and long."""
    rng = random.Random(97)  # noqa: S311
    return _soften(_diffuse(explosion(2.6, size=1.7, debris=0.9, seed=98), 2.0, 0.12, rng), 2600)


def damage_k() -> Samples:
    """Start of the new explosion of the ship."""
    return _cut_short(loss_g(), 0.18)


# The air roars around the ship during the entry into the atmosphere. Played over and over without a seam

ENTRY_LENGTH = 4.0
ENTRY_OVERLAP = 0.5


def _endless_noise(cutoff: float, seed: int, *, band: bool) -> Samples:
    """Return noise whose end leads over to its start."""
    whole = noise(ENTRY_LENGTH + ENTRY_OVERLAP, lambda _t: cutoff, lambda _t: 1.0, seed=seed, band=band)
    count, overlap = round(ENTRY_LENGTH * RATE), round(ENTRY_OVERLAP * RATE)
    out = whole[:count]
    for i in range(overlap):
        turn = 0.5 * math.pi * i / overlap
        out[i] = math.sin(turn) * whole[i] + math.cos(turn) * whole[count + i]
    return out


def _roar(rumble: float, body: float, hiss: float) -> Samples:
    """Return a jet: a deep rumble, a body in the middle, and hiss, all of which surge a little."""
    layers = mix(
        (0.0, rumble, _endless_noise(230, 80, band=False)),
        (0.0, body, _endless_noise(620, 81, band=True)),
        (0.0, hiss, _endless_noise(2400, 82, band=True)),
    )
    turn = math.tau / len(layers)  # Whole numbers of surges, so that they fit the loop as well
    return drive(
        [v * (1.0 + 0.12 * math.sin(3 * turn * i) + 0.08 * math.sin(7 * turn * i)) for i, v in enumerate(layers)], 1.5
    )


def entry_a() -> Samples:
    """Deep roar."""
    return _roar(2.4, 1.3, 0.2)


def lift_a() -> Samples:
    """Hydraulic lift, deck stop and transfer rollers."""

    def motor(t: float) -> float:
        return min(1.0, t / 0.23, (1.2 - t) / 0.25)

    return mix(
        (0.0, 0.24, tone(1.2, lambda t: 78 + 62 * motor(t), motor, ratio=2.04, bite=lambda t: 1.6 * motor(t))),
        (0.0, 1.4, noise(1.2, lambda t: 380 + 900 * motor(t), motor)),
        (1.2, 0.8, tone(0.5, glide(145, 52, 0.09), lambda t: decay(t, 0.5))),
        (
            1.2,
            0.85,
            noise(1.45, lambda _t: 430, lambda t: min(1.0, (1.45 - t) * 5) * (0.8 + 0.2 * math.cos(52 * t)), seed=43),
        ),
    )


def _rail_scrape(length: float) -> Samples:
    """Rough contact excites several resonances in the steel rail."""

    def pressure(t: float) -> float:
        # The carriage crosses successive joints faster as it accelerates.
        joints = math.sin(math.pi * 17 * (t / length) ** 2) ** 8
        return min(1.0, t / 0.15, (length - t) / 0.06) * (0.58 + 0.42 * joints)

    return mix(
        (0.0, 0.18, noise(length, lambda _t: 486, pressure, seed=70, band=True, damping=0.045)),
        (0.0, 0.12, noise(length, lambda _t: 1073, pressure, seed=70, band=True, damping=0.062)),
        (0.0, 0.28, noise(length, glide(950, 2300, length), pressure, seed=71, band=True, damping=0.65)),
    )


def rail_a() -> Samples:
    """Accelerating coils and the rush past the lip."""
    length = 2.4  # First wave, opening.RAIL_TIMES[0]
    return drive(
        mix(
            (0.0, 0.9, tone(0.55, glide(180, 46, 0.14), lambda t: decay(t, 0.55))),
            (
                0.0,
                0.18,
                tone(
                    length,
                    glide(77, 975, length),
                    lambda t: math.sin(math.pi * t / length) ** 0.5,
                    ratio=2.1,
                    bite=lambda t: 1.4 - t / length,
                ),
            ),
            (0.0, 1.0, _rail_scrape(length)),
            (0.0, 2.5, noise(length, glide(126, 715, length), lambda t: t / length, seed=59)),
            (length, 2.6, noise(0.65, glide(1510, 84, 0.45), lambda t: decay(t, 0.85), seed=60)),
        ),
        1.5,
    )


def rumble_a() -> Samples:
    """Pressure rolling up the shaft from the surge to the cut outdoors."""
    length = 12.6
    rng = random.Random(205)  # noqa: S311
    surge = _wander(length, 3.5, 0.34, rng)

    def level(t: float) -> float:
        return min(1.0, t / 1.2, (length - t) / 0.45) * surge(t)

    return drive(
        mix(
            (0.0, 4.5, noise(length, lambda _t: 95, level, seed=90)),
            (0.0, 1.2, noise(length, glide(160, 410, length), level, seed=91, band=True)),
        ),
        2.1,
    )


def collapse_a() -> Samples:
    """Staggered heavy impacts followed by a shower of smaller fragments."""
    rng = random.Random(206)  # noqa: S311
    layers: list[tuple[float, float, Samples]] = []
    for i, at in enumerate((0.0, 0.1, 0.35, 0.5, 0.6)):
        layers.extend(
            (
                (at, 0.72, tone(0.65, glide(118 - 8 * i, 39, 0.14), lambda t: decay(t, 0.75, 0.008))),
                (at, 3.5, noise(1.3, glide(600, 78, 0.4), lambda t: decay(t, 1.9), seed=120 + i)),
            )
        )
    for i in range(110):
        at = rng.uniform(0.04, 1.65)
        layers.append((at, 1.1 * (1.7 - at), click(rng.uniform(280, 2900), rng.uniform(0.015, 0.09), 150 + i)))
    return drive(mix(*layers), 1.4)


def crane_a() -> Samples:
    """Steel buckles under load, then the girders strike the floor."""
    strain = _wander(1.8, 12, 0.55, random.Random(207))  # noqa: S311
    girder = ring(1.1, [(103, 0.7, 1.0), (277, 0.55, 1.3), (634, 0.35, 0.65), (1290, 0.12, 0.45)])
    return drive(
        mix(
            (
                0.0,
                0.48,
                noise(
                    1.8,
                    glide(370, 175, 1.8),
                    lambda t: strain(t) * min(1.0, t / 0.6),
                    seed=93,
                    band=True,
                    damping=0.035,
                ),
            ),
            (1.8, 0.8, girder),
            (1.95, 0.55, girder),
            (2.25, 0.4, girder),
            (1.8, 2.8, noise(1.1, glide(1350, 125, 0.55), lambda t: decay(t, 1.5), seed=94)),
        ),
        1.3,
    )


def rocket_a() -> Samples:
    """Turbulent exhaust during the climb, thinning out at orbit."""

    def thrust(t: float) -> float:
        return min(1.0, t / 0.45, (10 - t) / 1.2) * (0.65 + 0.35 * min(1.0, max(0.0, t - 4.5)))

    return drive(
        mix(
            (0.0, 3.8, noise(10, lambda _t: 165, thrust, seed=61)),
            (0.0, 1.4, noise(10, glide(310, 780, 10), thrust, seed=62, band=True)),
            (0.0, 0.42, noise(10, lambda _t: 2700, thrust, seed=63, band=True)),
        ),
        2.0,
    )


def boost_a() -> Samples:
    """Pressure builds, ignites and falls away into the distance."""
    return drive(
        mix(
            (0.0, 0.26, tone(0.5, glide(85, 640, 0.5), lambda t: math.sin(math.tau * t))),
            (0.4, 1.0, tone(1.2, glide(125, 39, 0.42), lambda t: decay(t, 1.2, 0.024))),
            (0.4, 4.2, noise(1.95, glide(440, 90, 1.95), lambda t: decay(t, 2.9, 0.12), seed=64)),
            (0.32, 1.5, noise(1.9, glide(3500, 200, 1.5), lambda t: decay(t, 2.15, 0.19), seed=65, band=True)),
        ),
        1.7,
    )


CANDIDATES: dict[str, tuple[Callable[[], Samples], ...]] = {
    "escape": (rumble_a, collapse_a, crane_a),
    "launch": (lift_a, rail_a, rocket_a, boost_a),
    "missile": (missile_u,),
    "laser": (laser_o,),
    "entry": (entry_a,),
    "lock": (lock_g,),
    "damage": (damage_k,),
    "loss": (loss_g,),
    "blast": (blast_d,),
    "kill": (kill_c,),
    "shield": (shield_b,),
    "boom": (boom_b,),
    "alarm": (alarm_a,),
}
# The sounds of the game by the names of their files
CHOSEN: dict[str, Callable[[], Samples]] = {
    "lift": lift_a,
    "rail": rail_a,
    "rumble": rumble_a,
    "collapse": collapse_a,
    "crane": crane_a,
    "rocket": rocket_a,
    "boost": boost_a,
    **{f"laser_{i + 1}": partial(laser_o, 40 + i) for i in range(4)},
    **{f"missile_{count}": partial(missile_u, count) for count in range(1, 7)},
    "lock": lock_g,
    "hit": damage_k,
    "loss": loss_g,
    "blast": blast_d,
    "kill": kill_c,
    "shield": shield_b,
    "boom": boom_b,
    "alarm": alarm_a,
    "entry": entry_a,
}
TITLES = {
    "escape": "拠点崩壊",
    "launch": "発艦と帰還",
    "shield": "バリアに弾かれる音（空気のあるステージだけ）",
    "boom": "ボスの爆発（空気のあるステージだけ）",
    "alarm": "警告",
    "entry": "大気圏突入",
    "laser": "自機のレーザー",
    "lock": "ロックオン成立",
    "missile": "ミサイル発射",
    "damage": "自機の被弾",
    "loss": "自機の爆発（全ステージ）",
    "blast": "敵の爆発（空気のあるステージだけ）",
    "kill": "撃破の確認音（宇宙で爆発音の代わりに鳴らす場合）",
}
LABELS = {
    "lift_a": "昇降機と搬送",
    "rail_a": "カタパルト",
    "rumble_a": "縦坑の地鳴り",
    "collapse_a": "柱と瓦礫の落下",
    "crane_a": "クレーンの倒壊",
    "rocket_a": "大気中の上昇",
    "boost_a": "最大噴射",
    "laser_o": "放電の「パチッ」に「シャー」が続く（決定）",
    "entry_a": "低く深い「ゴー」（決定）",
    "lock_g": "素直な「ピ」（決定）",
    "missile_u": "ボルトが滑って止まる「ガシャッ」（決定）",
    "loss_g": "近くて重い爆発と破片（決定）",
    "damage_k": "自機の爆発の出だし（決定）",
    "kill_c": "低いクリック（決定）",
    "shield_b": "硬い面に当たる「キッ」（決定）",
    "alarm_a": "低い「ブッブッ」（決定）",
    "blast_d": "少し近く、破片がはじける（決定）",
    "boom_b": "大きく、ゆっくり、長い（決定）",
}
LASER_INTERVAL = 0.14  # PLAYER_FIRE_INTERVAL of the game


def in_use(name: str, sound: Callable[..., Samples]) -> Samples | None:
    """Return the sound as often as it is heard in the game, or None if it comes alone."""
    kind = name.split("_")[0]
    if kind == "laser":
        shots = [finish(sound(seed)) for seed in range(40, 44)]  # The same noise over and over would rattle
        return mix(*[(LASER_INTERVAL * i, 1.0, shots[i % len(shots)]) for i in range(16)])
    if kind == "lock":
        once = finish(sound())
        return mix(*[(0.16 * i, 1.0, once) for i in range(6)])
    if kind == "missile":  # Salvos of one, two, three, and six
        return mix(*[(0.8 * i, 0.7 + 0.05 * count, finish(sound(count))) for i, count in enumerate((1, 2, 3, 6))])
    if kind == "damage":  # Two hits, and then the loss of the ship for comparison
        once = finish(sound())
        return mix((0.0, 1.0, once), (0.7, 1.0, once), (1.5, 1.0, finish(loss_g())))
    if kind in ("blast", "kill", "shield"):
        once = finish(sound())
        return mix(*[(at, 1.0, once) for at in (0.0, 0.35, 0.5, 0.62, 1.3)])
    return None


def finish_loop(samples: Samples) -> Samples:
    """Bring the peak to the common level, but leave the ends as they are."""
    middle = sum(samples) / len(samples)
    peak = max(abs(value - middle) for value in samples)
    return [PEAK * (value - middle) / peak for value in samples]


def save(path: Path, samples: Samples) -> None:
    """Write a mono WAV file of 16 bits."""
    data = array("h", (round(32767 * value) for value in samples))
    if sys.byteorder == "big":
        data.byteswap()
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(data.tobytes())


def preview(out: Path) -> None:
    """Save all candidates, and a page that plays them."""
    out.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    for kind, sounds in CANDIDATES.items():
        rows.append(f"<h2>{html.escape(TITLES[kind])}</h2>")
        for sound in sounds:
            name = sound.__name__
            is_loop = kind == "entry"
            save(out / f"{name}.wav", (finish_loop if is_loop else finish)(sound()))
            title, loop = ("くり返し", " loop") if is_loop else ("単発", "")
            players = f'<span>{title} <audio controls{loop} src="{name}.wav"></audio></span>'
            repeated = in_use(name, sound)
            if repeated is not None:
                save(out / f"{name}_in_use.wav", finish(repeated))
                players += f'<span>連続 <audio controls src="{name}_in_use.wav"></audio></span>'
            label = f"{name[-1].upper()}: {html.escape(LABELS[name])}"
            rows.append(f"<div><b>{label}</b>{players}</div>")
    page = f"""<!DOCTYPE html>
<html lang="ja"><meta charset="utf-8"><title>dswarm 効果音の候補</title>
<style>
body {{ font: 16px/1.6 sans-serif; max-width: 62rem; margin: 2rem auto; padding: 0 1rem; }}
h2 {{ font-size: 1.1rem; margin: 2rem 0 .5rem; }}
div {{ display: flex; flex-wrap: wrap; gap: .5rem 1.5rem; align-items: center; margin: .5rem 0; }}
b {{ width: 17rem; font-weight: normal; }}
span {{ display: flex; align-items: center; gap: .5rem; }}
audio {{ height: 2.2rem; width: 15rem; }}
</style>
<h1>効果音の候補</h1>
{chr(10).join(rows)}
</html>
"""
    (out / "index.html").write_text(page, encoding="utf-8")


def export(out: Path) -> None:
    """Save the sounds that the game plays."""
    for name, sound in CHOSEN.items():
        save(out / f"{name}.wav", (finish_loop if name == "entry" else finish)(sound()))


def main() -> None:
    """Save the candidates or the chosen sounds."""
    parser = argparse.ArgumentParser(description="Synthesize the sound effects of the game.")
    parser.add_argument("command", choices=("preview", "export"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    (preview if args.command == "preview" else export)(args.out)


if __name__ == "__main__":
    main()
