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


def ring(seconds: float, partials: Sequence[tuple[float, float, float]], attack: float = 0.001) -> Samples:
    """Return struck metal or glass: partials of a frequency, a level, and a length."""
    return mix(
        *[(0.0, a, tone(seconds, lambda _t, f=f: f, lambda t, d=d: decay(t, d, attack))) for f, a, d in partials]
    )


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


def click(pitch: float, length: float, seed: int = 20) -> Samples:
    """Return a dry click around a pitch."""
    return noise(1.5 * length, lambda _t: pitch, lambda t: decay(t, length, 0.0003), seed=seed, band=True, damping=0.35)


# Inside the cockpit, the pilot hears the housings and mounts through the airframe.


def _plasma_body(seed: int, detune: float, delay: float = 0.0) -> list[tuple[float, float, Samples]]:
    """Return the plasma discharge body and deep trailing double-formant airglow."""
    return [
        (
            delay,
            0.78,
            noise(
                0.045,
                glide(7200, 2100, 0.032),
                lambda t: decay(t, 0.038, 0.0004),
                seed=seed,
                band=True,
                damping=0.45,
            ),
        ),
        (delay, 0.44, tone(0.085, glide(210, 88, 0.03), lambda t: decay(t, 0.075, 0.0015))),
        (
            delay,
            0.44,
            noise(
                0.16,
                glide(3300 * detune, 1600 * detune, 0.10),
                lambda t: decay(t, 0.145, 0.002),
                seed=seed + 4,
                band=True,
                damping=0.10,
            ),
        ),
        # Lingering double-formant plasma airglow tail (noise-only)
        (
            delay + 0.01,
            0.30,
            noise(
                0.56,
                glide(2850 * detune, 1080 * detune, 0.54),
                lambda t: min(1.0, t / 0.028) * math.exp(-5.0 * t / 0.56),
                seed=seed + 12,
                band=True,
                damping=0.065,
            ),
        ),
        (
            delay + 0.01,
            0.28,
            noise(
                0.56,
                glide(1480 * detune, 540 * detune, 0.54),
                lambda t: min(1.0, t / 0.028) * math.exp(-5.0 * t / 0.56),
                seed=seed + 16,
                band=True,
                damping=0.095,
            ),
        ),
        (
            delay + 0.01,
            0.19,
            noise(
                0.48,
                glide(4400, 1950, 0.46),
                lambda t: min(1.0, t / 0.025) * math.exp(-5.4 * t / 0.48),
                seed=seed + 20,
                band=True,
                damping=0.32,
            ),
        ),
    ]


def _spark_impulse(seconds: float, pitch: float, seed: int) -> Samples:
    """Return a sharp, hard-clipped electrical spark transient."""
    rng = random.Random(seed)  # noqa: S311
    raw = [
        math.sin(math.tau * pitch * (i / RATE))
        * (0.4 + 0.6 * rng.uniform(-1.0, 1.0))
        * decay(i / RATE, seconds, 0.0001)
        for i in range(round(seconds * 1.4 * RATE))
    ]
    return drive(raw, 4.5)


def laser_a(seed: int = 40) -> Samples:
    """Bright jagged twin-spark electric zap opening into a sharp plasma discharge and deep airglow."""
    detune = 1.0 + 0.015 * ((seed - 41.5) / 1.5)
    rng = random.Random(seed + 90)  # noqa: S311
    gap = 0.0085 + rng.uniform(0.0, 0.002)
    zap = drive(
        mix(
            (0.0, 1.25, _spark_impulse(0.007, 3800 * detune, seed + 91)),
            (
                0.0,
                0.90,
                tone(
                    0.018,
                    glide(4600 * detune, 1650 * detune, 0.009),
                    lambda t: decay(t, 0.015, 0.0001),
                    ratio=2.37,
                    bite=lambda t: 3.4 * math.exp(-120.0 * t),
                ),
            ),
            (gap, 1.35, _spark_impulse(0.010, 2200 * detune, seed + 92)),
            (
                gap,
                0.95,
                tone(
                    0.024,
                    glide(2950 * detune, 840 * detune, 0.014),
                    lambda t: decay(t, 0.021, 0.0001),
                    ratio=3.41,
                    bite=lambda t: 3.8 * math.exp(-95.0 * t),
                ),
            ),
        ),
        2.4,
    )
    return drive(mix((0.0, 1.2, zap), *_plasma_body(seed, detune, delay=0.018)), 1.35)


PYLON_PITCHES = (1.00, 1.04, 0.96, 1.08, 0.93, 1.02)


def missile_a(count: int = 1) -> Samples:
    """Heavy hardpoint recoil and twin-band roaring rocket plumes."""
    lead = 0.025
    step = 0.062
    layers: list[tuple[float, float, Samples]] = [
        (0.0, 0.65, noise(0.09, glide(3200, 700, 0.08), lambda t: decay(t, 0.09, 0.006), seed=460, band=True)),
    ]
    for i in range(count):
        at = lead + i * step
        p = PYLON_PITCHES[i % len(PYLON_PITCHES)]
        layers.extend(
            (
                (
                    at,
                    0.88,
                    tone(
                        0.15,
                        glide(168 * p, 52, 0.055),
                        lambda t: decay(t, 0.14, 0.0015),
                        ratio=1.5,
                        bite=lambda t: 0.5 * math.exp(-26 * t),
                    ),
                ),
                (at, 0.68, click(4600 * p, 0.01, 470 + i)),
                (
                    at + 0.008,
                    1.05,
                    noise(
                        0.24,
                        glide(2700 * p, 520, 0.19),
                        lambda t: decay(t, 0.23, 0.005),
                        seed=480 + i,
                        band=True,
                        damping=0.52,
                    ),
                ),
                (
                    at + 0.008,
                    0.72,
                    noise(
                        0.21,
                        glide(6400, 1950, 0.16),
                        lambda t: decay(t, 0.20, 0.004),
                        seed=490 + i,
                        band=True,
                        damping=0.42,
                    ),
                ),
            )
        )
    layers.append(
        (
            lead + 0.01,
            1.45,
            noise(lead + count * step + 0.26, glide(240, 68, 0.42), lambda t: decay(t, 0.58, 0.03), seed=500),
        )
    )
    return drive(mix(*layers), 1.5)


def _armour_strike() -> Samples:
    """The initial impact as the ship breaks up."""
    return drive(
        mix(
            (0.0, 1.7, noise(0.18, glide(5200, 390, 0.12), lambda t: decay(t, 0.25), seed=310)),
            (0.003, 0.8, ring(0.29, [(213, 0.8, 0.36), (574, 0.5, 0.22), (1445, 0.33, 0.13)])),
            (0.037, 1.3, noise(0.23, glide(2700, 570, 0.13), lambda t: decay(t, 0.33), seed=311, band=True)),
            (0.012, 0.8, tone(0.24, glide(177, 54, 0.055), lambda t: decay(t, 0.34))),
        ),
        1.65,
    )


def damage_a() -> Samples:
    """A blunt double knock and a dragging panel, heard through the hull."""
    # Uneven contact changes the strength of the friction, while the panel's resonances stay fixed.
    rng = random.Random(312)  # noqa: S311
    pressure = _wander(0.45, 23, 0.32, rng)
    grain = _wander(0.45, 370, 0.65, rng)

    def friction(t: float) -> float:
        return min(1.0, t / 0.065, (0.45 - t) / 0.19) * pressure(t) * grain(t) * math.exp(-2.7 * t)

    return drive(
        mix(
            (0.0, 1.0, ring(0.39, [(83, 0.9, 0.49), (159, 0.55, 0.27), (351, 0.34, 0.19)])),
            (0.078, 0.52, ring(0.25, [(91, 0.8, 0.33), (244, 0.4, 0.19)])),
            (0.02, 0.62, noise(0.45, lambda _t: 540, friction, seed=313, band=True, damping=0.82)),
            (0.02, 0.42, noise(0.45, lambda _t: 1530, friction, seed=314, band=True, damping=0.92)),
            (0.02, 0.15, noise(0.45, lambda _t: 3350, friction, seed=315, band=True)),
        ),
        1.65,
    )


def scrape_a() -> Samples:
    """One blunt knock, with a short hollow resonance through the frame."""
    body = ring(0.32, [(96, 0.92, 0.39), (173, 0.63, 0.29), (312, 0.34, 0.17), (547, 0.16, 0.09)])
    contact = noise(0.075, lambda _t: 1150, lambda t: decay(t, 0.105, 0.001), seed=337)
    return drive(mix((0.0, 1.5, contact), (0.001, 0.86, body)), 1.25)


def loss_a() -> Samples:
    """The hull tears open and breaks apart around the listener."""
    return drive(
        mix(
            (0.0, 0.8, _armour_strike()),
            (0.048, 1.2, explosion(1.55, size=1.18, debris=1.35, seed=314)),
            (0.17, 0.65, ring(0.85, [(104, 0.7, 0.85), (289, 0.4, 0.65), (722, 0.32, 0.54)])),
            (0.32, 0.65, explosion(0.91, size=0.76, debris=0.7, seed=315)),
        ),
        1.6,
    )


# The instruments have short, dry envelopes to cut through sustained fire.


def lock_a() -> Samples:
    """One identical pulse per acquired target, shorter than the lock interval."""
    return tone(0.054, glide(1020, 1280, 0.012), lambda t: decay(t, 0.099, 0.005))


def kill_a() -> Samples:
    """Deep clean low electronic pulse (120 Hz, 110 ms), well below lock_a."""
    return tone(
        0.11,
        lambda _t: 120,
        lambda t: min(1.0, t / 0.005, (0.11 - t) / 0.045),
        ratio=2.0,
        bite=lambda _t: 0.28,
    )


def alarm_b() -> Samples:
    """Three clipped warning pulses at a single frequency."""
    pulse = tone(
        0.135, lambda _t: 265, lambda t: min(1.0, t / 0.009, (0.135 - t) / 0.025), ratio=2.0, bite=lambda _t: 1.12
    )
    return mix(*[(i * 0.205, 1.0, pulse) for i in range(3)])


# Outside sounds lose their sharp edges on the way through the atmosphere.


def impact_a() -> Samples:
    """Distant armour hit without a detonation."""
    return mix(
        (0.0, 1.2, noise(0.15, glide(1650, 290, 0.1), lambda t: decay(t, 0.2), seed=317)),
        (0.006, 0.38, ring(0.18, [(321, 0.75, 0.23), (781, 0.42, 0.19)])),
    )


def mortar_a() -> Samples:
    """A heavy, deep mortar thwomp from a ground howitzer."""
    return _soften(
        drive(
            mix(
                (
                    0.0,
                    1.15,
                    tone(
                        0.36,
                        glide(168, 62, 0.11),
                        lambda t: decay(t, 0.32, 0.006),
                        ratio=1.5,
                        bite=lambda t: 0.55 * math.exp(-16 * t),
                    ),
                ),
                (0.0, 0.36, ring(0.28, [(215, 0.75, 0.22), (485, 0.40, 0.14), (860, 0.18, 0.08)], attack=0.003)),
                (
                    0.0,
                    0.90 * math.sqrt(0.65),
                    noise(
                        0.24,
                        glide(1100, 210, 0.14),
                        lambda t: decay(t, 0.22, 0.006),
                        seed=411,
                        band=True,
                        damping=0.65,
                    ),
                ),
                (0.0, 1.10, noise(0.38, glide(310, 88, 0.28), lambda t: decay(t, 0.36, 0.012), seed=412)),
            ),
            1.5,
        ),
        1750,
    )


def bomb_a() -> Samples:
    """A crisp pneumatic release as a bomber drops a bomb."""
    return _soften(
        drive(
            mix(
                (0.0, 0.42, ring(0.12, [(520, 0.6, 0.08), (1240, 0.45, 0.06), (2180, 0.22, 0.04)], attack=0.0008)),
                (
                    0.004,
                    1.05,
                    tone(
                        0.22,
                        glide(310, 118, 0.065),
                        lambda t: decay(t, 0.18, 0.002),
                        ratio=2.41,
                        bite=lambda t: 0.40 * math.exp(-30 * t),
                    ),
                ),
                (
                    0.004,
                    0.80 * math.sqrt(0.32),
                    noise(
                        0.16,
                        glide(2400, 480, 0.09),
                        lambda t: decay(t, 0.14, 0.003),
                        seed=431,
                        band=True,
                        damping=0.32,
                    ),
                ),
                (0.008, 0.55, noise(0.20, glide(460, 160, 0.12), lambda t: decay(t, 0.18, 0.004), seed=432)),
            ),
            1.2,
        ),
        3200,
    )


def siege_mortar_a() -> Samples:
    """A distant, weighty fortress mortar launch with terrain reflections."""
    base = mix(
        (
            0.0,
            1.12,
            tone(
                0.35,
                glide(174, 65, 0.11),
                lambda t: decay(t, 0.31, 0.006),
                ratio=1.5,
                bite=lambda t: 0.42 * math.exp(-16 * t),
            ),
        ),
        (0.0, 0.28, ring(0.26, [(218, 0.72, 0.21), (490, 0.36, 0.13), (850, 0.14, 0.07)], attack=0.003)),
        (
            0.0,
            0.88 * math.sqrt(0.62),
            noise(0.24, glide(1000, 200, 0.14), lambda t: decay(t, 0.22, 0.007), seed=441, band=True, damping=0.62),
        ),
        (0.0, 1.12, noise(0.36, glide(300, 84, 0.26), lambda t: decay(t, 0.34, 0.013), seed=442)),
    )
    rng = random.Random(443)  # noqa: S311
    layers = [(0.0, 1.0, base)]
    dull = _soften(base, 720)
    for k in range(6):
        at = 0.06 + k * 0.045 + rng.uniform(0.0, 0.02)
        layers.append((at, 0.22 * math.exp(-3.2 * at) * rng.choice((-1.0, 1.0)), dull))
    return _soften(drive(mix(*layers), 1.45), 1650)


def shield_a() -> Samples:
    """A glancing strike that rings upwards and disperses."""
    return mix(
        (
            0.0,
            0.7,
            noise(0.19, glide(630, 2300, 0.15), lambda t: decay(t, 0.31, 0.008), seed=318, band=True, damping=0.14),
        ),
        (0.0, 0.24, tone(0.2, glide(410, 915, 0.16), lambda t: decay(t, 0.31, 0.008), ratio=1.42, bite=lambda _t: 1.3)),
    )


def blast_a() -> Samples:
    """A low, compact burst behind a breaking shell."""
    return _soften(
        mix(
            (0.0, 0.55, impact_a()),
            (0.025, 1.0, explosion(0.76, size=1.08, debris=0.36, seed=319)),
        ),
        1900,
    )


def boom_a() -> Samples:
    """A succession of failures and a rolling pressure wave."""
    return _soften(
        drive(
            mix(
                (0.0, 0.9, explosion(1.43, size=1.2, debris=0.58, seed=320)),
                (0.18, 1.15, explosion(2.45, size=1.8, debris=1.15, seed=321)),
                (0.56, 0.52, explosion(1.3, size=0.95, debris=0.47, seed=322)),
                (0.12, 3.1, noise(2.6, glide(165, 62, 2.4), lambda t: decay(t, 3.9, 0.34), seed=323)),
            ),
            1.5,
        ),
        2150,
    )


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


# Preserve the two original explosions used by the ending.


def blast_d() -> Samples:
    """A little nearer, with crackling debris."""
    rng = random.Random(95)  # noqa: S311
    return _soften(_diffuse(explosion(0.9, size=0.7, debris=0.8, seed=96), 0.6, 0.08, rng), 3200)


def boom_b() -> Samples:
    """Large, slow, and long."""
    rng = random.Random(97)  # noqa: S311
    return _soften(_diffuse(explosion(2.6, size=1.7, debris=0.9, seed=98), 2.0, 0.12, rng), 2600)


# Seamless noise beds for atmospheric entry and attitude jets

LOOP_LENGTH = 4.0
LOOP_OVERLAP = 0.5


def _endless_noise(cutoff: float, seed: int, *, band: bool, damping: float = 1.2) -> Samples:
    """Return noise whose end leads over to its start."""
    whole = noise(LOOP_LENGTH + LOOP_OVERLAP, lambda _t: cutoff, lambda _t: 1.0, seed=seed, band=band, damping=damping)
    count, overlap = round(LOOP_LENGTH * RATE), round(LOOP_OVERLAP * RATE)
    out = whole[:count]
    for i in range(overlap):
        turn = 0.5 * math.pi * i / overlap
        out[i] = math.sin(turn) * whole[i] + math.cos(turn) * whole[count + i]
    return out


def _match_rms(samples: Samples, target: float) -> Samples:
    """Scale samples to a target root-mean-square level."""
    level = math.sqrt(sum(value * value for value in samples) / max(1, len(samples)))
    if level <= 0.0:
        return samples
    scale = target / level
    return [value * scale for value in samples]


def _glass_ring(seconds: float, partials: Sequence[tuple[float, float, float]], attack: float = 0.0003) -> Samples:
    """Return a clean, sharp-attack glass resonance without softening its onset."""
    count = round(seconds * RATE)
    out = [0.0] * count
    for freq, amp, length in partials:
        step = math.tau * freq / RATE
        for i in range(count):
            out[i] += amp * decay(i / RATE, length, attack) * math.sin(step * i)
    return out


def _glass_strike(seed: int, pitch_scale: float) -> Samples:
    """A crisp crystalline fracture at the moment the beam ignites."""
    rng = random.Random(seed)  # noqa: S311
    partials = (
        (1420.0 * pitch_scale, 0.36, 0.24),
        (2295.0 * pitch_scale, 0.45, 0.20),
        (3710.0 * pitch_scale, 0.38, 0.16),
        (5190.0 * pitch_scale, 0.28, 0.12),
        (7180.0 * pitch_scale, 0.18, 0.08),
    )
    snap = noise(
        0.035,
        lambda t: (8500.0 - 4000.0 * t / 0.035) * pitch_scale,
        lambda t: decay(t, 0.024, 0.0002),
        seed=seed + 1,
        band=True,
        damping=0.6,
    )
    layers: list[tuple[float, float, Samples]] = [
        (0.0, 0.90, _glass_ring(0.28, partials)),
        (0.0, 0.75 * math.sqrt(0.6), snap),
    ]
    for k in range(4):
        at = 0.002 + k * 0.005 + rng.uniform(0.0, 0.003)
        freq = rng.uniform(3500.0, 8200.0) * pitch_scale
        layers.append((at, 0.28 * (1.0 - k * 0.16), _glass_ring(0.08, ((freq, 1.0, 0.05),), attack=0.0002)))
    strike = mix(*layers)
    peak = max(map(abs, strike)) or 1.0
    return [value / peak for value in strike]


LOOP_SOUNDS = {"entry", "thruster", "boss_beam"}


def boss_beam() -> Samples:
    """A hard, glassy beam: crystalline ignition over ringing glass partials and fracturing shards."""
    count = round(LOOP_LENGTH * RATE)
    # Each mode completes a whole number of cycles over the four-second loop.
    modes = ((1760.0, 0.24), (2848.0, 0.32), (2856.0, 0.12), (4610.0, 0.22), (6480.0, 0.11))
    core = [sum(amp * math.sin(math.tau * freq * i / RATE) for freq, amp in modes) for i in range(count)]

    # Continuous stream of tiny crystalline fractures wrapped seamlessly across the loop.
    rng = random.Random(920)  # noqa: S311
    shards = [0.0] * count
    at = 0.015
    while at < LOOP_LENGTH:
        f1 = rng.uniform(2600.0, 7800.0)
        f2 = min(11000.0, f1 * rng.choice((1.41, 1.618, 1.87, 2.13)))
        dur = rng.uniform(0.025, 0.065)
        amp = rng.uniform(0.18, 0.45)
        piece = _glass_ring(dur * 1.4, ((f1, 0.8, dur), (f2, 0.45, dur * 0.7)), attack=0.0002)
        start = round(at * RATE)
        for j, sample in enumerate(piece):
            shards[(start + j) % count] += amp * sample
        at += rng.uniform(0.012, 0.032)

    sheen = _match_rms(_endless_noise(4900.0, 921, band=True, damping=0.14), 0.13)
    tight_mid = _match_rms(_endless_noise(980.0, 922, band=True, damping=0.12), 0.10)
    strike = _glass_strike(925, 1.15)
    core_matched = _match_rms(core, 0.22)
    shards_matched = _match_rms(shards, 0.18)
    out = [
        0.72 * c + 0.95 * s + 0.85 * h + 0.65 * m
        for c, s, h, m in zip(core_matched, shards_matched, sheen, tight_mid, strict=True)
    ]
    for i, sample in enumerate(strike):
        out[i] += 0.75 * sample
    return out


def _endless_hum(modes: Sequence[tuple[float, float]]) -> Samples:
    """Return a seamless loop of harmonic modes. Frequencies must be multiples of 0.5 Hz for stereo widening."""
    count = round(LOOP_LENGTH * RATE)
    return [sum(amp * math.sin(math.tau * freq * i / RATE) for freq, amp in modes) for i in range(count)]


def thruster_a() -> Samples:
    """Sleek plasma/ion drive resonance with a silky high-band stream."""
    base_hum = _endless_hum(((64.0, 0.36), (96.0, 0.28), (128.0, 0.22), (192.0, 0.16), (256.0, 0.09), (320.0, 0.05)))
    hum = _match_rms(
        [
            v * (1.0 + 0.12 * math.sin(math.tau * 3.5 * i / RATE) + 0.08 * math.sin(math.tau * 7.0 * i / RATE))
            for i, v in enumerate(base_hum)
        ],
        0.22,
    )
    low = _match_rms(_endless_noise(175, 357, band=False), 0.20)
    ion_mid = _match_rms(_endless_noise(2350, 358, band=True, damping=0.22), 0.14)
    ion_high = _match_rms(_endless_noise(5100, 359, band=True, damping=0.35), 0.09)
    return drive([h + lo + m + hi for h, lo, m, hi in zip(hum, low, ion_mid, ion_high, strict=True)], 1.15)


def entry_b() -> Samples:
    """A buffeting hull and turbulent flow past the canopy."""
    hull = _endless_noise(132, 324, band=False)
    panel = _endless_noise(287, 325, band=True)
    wind = _endless_noise(1420, 326, band=True)
    turn = math.tau / len(hull)
    return drive(
        [
            (3.2 * low + 1.25 * mid) * (1 + 0.21 * math.sin(5 * turn * i) + 0.13 * math.sin(13 * turn * i))
            + 0.49 * high * (1 + 0.28 * math.sin(3 * turn * i))
            for i, (low, mid, high) in enumerate(zip(hull, panel, wind, strict=True))
        ],
        1.9,
    )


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
    "escape": (rumble_a, collapse_a, crane_a, blast_d, boom_b),
    "launch": (lift_a, rail_a, rocket_a, boost_a),
    "missile": (missile_a,),
    "laser": (laser_a,),
    "thruster": (thruster_a,),
    "boss_beam": (boss_beam,),
    "mortar": (mortar_a,),
    "bomb": (bomb_a,),
    "siege_mortar": (siege_mortar_a,),
    "entry": (entry_b,),
    "lock": (lock_a,),
    "kill": (kill_a,),
    "damage": (damage_a,),
    "scrape": (scrape_a,),
    "impact": (impact_a,),
    "loss": (loss_a,),
    "blast": (blast_a,),
    "shield": (shield_a,),
    "boom": (boom_a,),
    "alarm": (alarm_b,),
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
    **{f"laser_{i + 1}": partial(laser_a, 40 + i) for i in range(4)},
    **{f"missile_{count}": partial(missile_a, count) for count in range(1, 7)},
    "lock": lock_a,
    "kill": kill_a,
    "hit": damage_a,
    "scrape": scrape_a,
    "impact": impact_a,
    "core_blast": blast_d,
    "eruption": boom_b,
    "loss": loss_a,
    "blast": blast_a,
    "shield": shield_a,
    "boom": boom_a,
    "alarm": alarm_b,
    "thruster": thruster_a,
    "boss_beam": boss_beam,
    "mortar": mortar_a,
    "bomb": bomb_a,
    "siege_mortar": siege_mortar_a,
    "entry": entry_b,
}
TITLES = {
    "escape": "拠点崩壊",
    "launch": "発艦と帰還",
    "shield": "バリアに弾かれる音（空気のあるステージだけ）",
    "boom": "ボスの爆発（空気のあるステージだけ）",
    "alarm": "警告",
    "thruster": "姿勢制御と地上飛行のスラスター",
    "boss_beam": "敵拠点のボスと壁のレーザー砲",
    "mortar": "地上の榴弾砲（惑星ステージ）",
    "bomb": "爆撃機の投弾（惑星ステージ）",
    "siege_mortar": "迫撃砲要塞の砲撃（惑星ステージ）",
    "entry": "大気圏突入",
    "laser": "自機のレーザー",
    "lock": "ロックオン成立",
    "kill": "撃破の確認クリック（宇宙空間）",
    "missile": "ミサイル発射",
    "damage": "自機の被弾",
    "scrape": "自機の衝突",
    "impact": "敵への着弾（大気中）",
    "loss": "自機の爆発（全ステージ）",
    "blast": "敵の爆発（空気のあるステージだけ）",
}
LABELS = {
    "lift_a": "昇降機と搬送",
    "rail_a": "カタパルト",
    "rumble_a": "縦坑の地鳴り",
    "collapse_a": "柱と瓦礫の落下",
    "crane_a": "クレーンの倒壊",
    "rocket_a": "大気中の上昇",
    "boost_a": "最大噴射",
    "blast_d": "コアの爆発",
    "boom_b": "地表への噴出",
    "laser_a": "鋭い二連スパーク「ビチッ」と深く尾を引くプラズマ気流",
    "thruster_a": "プラズマ／イオン推進の共鳴音と繊細な気流（地上飛行では一定の音量で続く）",
    "boss_beam": "砕けるガラスの粒が走る硬い高音",
    "mortar_a": "重く低い迫撃砲の「ドムッ」",
    "bomb_a": "圧縮ガス射出のような硬い「カポンッ」",
    "siege_mortar_a": "重い発射音と遠い残響",
    "entry_b": "外板の振動と風切り音",
    "lock_a": "高い短音",
    "kill_a": "ごく低い電子短音",
    "missile_a": "重厚な射出衝撃と双帯域のロケット噴射",
    "loss_a": "機体の破断と誘爆",
    "damage_a": "鈍い二度打ちと外板の摩擦",
    "scrape_a": "低く一度響く「ごん」",
    "impact_a": "遠くで装甲をたたく音",
    "shield_a": "上に抜ける反射音",
    "alarm_b": "三連の警告音",
    "blast_a": "外殻の破裂と爆発",
    "boom_a": "連鎖する爆発と地響き",
}
LASER_INTERVAL = 0.14  # PLAYER_FIRE_INTERVAL of the game


def in_use(name: str, sound: Callable[..., Samples]) -> Samples | None:
    """Return the sound as often as it is heard in the game, or None if it comes alone."""
    kind = name.split("_")[0]
    if kind == "laser":
        shots = [finish(sound(seed)) for seed in range(40, 44)]  # The same noise over and over would rattle
        # 3-shot burst with pause to hear the lingering tail, then 10-shot rapid fire
        times = [*(LASER_INTERVAL * i for i in range(3)), *(1.1 + LASER_INTERVAL * i for i in range(10))]
        return mix(*[(at, 1.0, shots[i % len(shots)]) for i, at in enumerate(times)])
    if kind == "thruster":
        # Simulate short space attitude-control bursts (attack + 0.13s release) over the loop
        loop = finish_loop(sound())
        bursts = ((0.10, 0.18, 0.75), (0.65, 0.34, 1.0), (1.35, 0.14, 0.65), (1.65, 0.22, 0.9), (2.30, 0.55, 1.0))
        attack = 0.025
        release = 0.13
        out = [0.0] * round(3.3 * RATE)
        for start, hold, strength in bursts:
            a0 = round(start * RATE)
            a1 = round((start + hold + 0.22) * RATE)
            for i in range(a0, min(len(out), a1)):
                t = (i - a0) / RATE
                if t < attack:
                    env = t / attack
                elif t < hold:
                    env = 1.0
                else:
                    env = max(0.0, 1.0 - (t - hold) / release)
                out[i] += strength * env * loop[i % len(loop)]
        return out
    if kind == "lock":
        once = finish(sound())
        return mix(*[(0.07 * i, 1.0, once) for i in range(6)])
    if kind == "missile":  # Salvos of one, two, three, and six
        return mix(*[(0.8 * i, 0.7 + 0.05 * count, finish(sound(count))) for i, count in enumerate((1, 2, 3, 6))])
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
            is_loop = kind in LOOP_SOUNDS
            samples = (finish_loop if is_loop else finish)(sound())
            save(out / f"{name}.wav", samples)
            title, loop = ("くり返し", " loop") if is_loop else ("単発", "")
            players = f'<span>{title} <audio controls{loop} src="{name}.wav"></audio></span>'
            if kind == "damage":
                # Repeat the finished clip unchanged, just beyond the 1.1 s invulnerability window.
                repeated = mix(*[(1.2 * i, 1.0, samples) for i in range(3)])
            else:
                sequence = in_use(name, sound)
                repeated = finish(sequence) if sequence is not None else None
            if repeated is not None:
                save(out / f"{name}_in_use.wav", repeated)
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
        save(out / f"{name}.wav", (finish_loop if name in LOOP_SOUNDS else finish)(sound()))


def main() -> None:
    """Save the candidates or the chosen sounds."""
    parser = argparse.ArgumentParser(description="Synthesize the sound effects of the game.")
    parser.add_argument("command", choices=("preview", "export"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    (preview if args.command == "preview" else export)(args.out)


if __name__ == "__main__":
    main()
