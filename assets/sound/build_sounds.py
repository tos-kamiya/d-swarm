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


def _flow(seconds: float) -> Callable[[float], float]:
    """Return the level of a shot that sets in fast and fades evenly."""
    return lambda t: min(1.0, t / 0.004) * (1.0 - t / seconds) ** 1.5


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


def laser_l(seed: int = 40) -> Samples:
    """Noise alone, but narrow and saturated, so that it nearly whistles."""
    narrow = noise(0.3, glide(7600, 5600, 0.25), lambda _t: 1.0, seed=seed, band=True, damping=0.12)
    peak = max(map(abs, narrow))
    level = _flow(0.3)
    return _thin([level(i / RATE) * v for i, v in enumerate(drive([v / peak for v in narrow], 3.0))], 2500)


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


def _latch() -> Samples:
    """Return a latch that snaps: a light touch, and a hard edge right after it."""
    snap = mix((0.0, 1.0, click(3600, 0.012, 60)), (0.0, 0.5, click(1900, 0.018, 61)))
    return mix((0.0, 0.45, finish(click(4800, 0.006, 62))), (0.022, 1.0, finish(snap)))


def missile_k(count: int = 1) -> Samples:
    """One snap for each missile, all alike."""
    return mix(*[(0.05 * i, 1.0, _latch()) for i in range(count)])


# Metal that breaks


def _snaps(seconds: float, count: int, seed: int) -> Samples:
    """Return pieces of metal that snap off, ever more seldom and weaker."""
    rng = random.Random(seed)  # noqa: S311
    layers: list[tuple[float, float, Samples]] = []
    for _ in range(count):
        at = seconds * rng.random() ** 2
        f = rng.uniform(420, 2600)
        length = rng.uniform(0.02, 0.09)
        partials = [(f, 1.0, length), (1.47 * f, 0.8, 0.8 * length), (2.09 * f, 0.6, 0.5 * length)]
        piece = mix(
            (0.0, 0.7, ring(1.2 * length, partials)), (0.0, 1.0, click(1.8 * f, 0.4 * length, rng.randrange(999)))
        )
        layers.append((at, rng.uniform(0.4, 1.0) * (1.0 - 0.7 * at / seconds), piece))
    return mix(*layers)


def _clang(pitch: float) -> Samples:
    partials = [(183, 1.0, 0.4), (297, 0.8, 0.3), (521, 0.7, 0.25), (838, 0.5, 0.18), (1370, 0.4, 0.1)]
    thump = tone(0.25, glide(140, 50, 0.1), lambda t: decay(t, 0.25))
    return mix((0.0, 0.5, ring(0.45, [(pitch * f, a, d) for f, a, d in partials])), (0.0, 0.9, thump))


# The own ship is lost: heard in space too


def _burst(seconds: float, top: float, bottom: float, seed: int) -> Samples:
    """Return a crack that sinks to a rumble."""
    cutoff = glide(top, bottom, 0.4 * seconds)

    def level(t: float) -> float:
        lost = (top / cutoff(t)) ** 0.35  # Make up for a part of what the filter takes away
        return decay(t, 2.0 * seconds, 0.002) * lost * (1.0 - t / seconds)

    rumble = noise(seconds, cutoff, level, seed=seed)
    sweep = min(0.3, 0.5 * seconds)
    boom = tone(seconds, glide(120, 34, sweep), lambda t: decay(t, 0.8 * seconds, 0.003))
    return mix((0.0, 1.5, rumble), (0.0, 0.8, boom))


def _shattered() -> Samples:
    """Return a blow, and plates that crack to pieces."""
    crack = noise(0.14, glide(7000, 900, 0.09), lambda t: decay(t, 0.14), seed=3)
    return drive(mix((0.0, 0.8, _clang(1.0)), (0.0, 1.0, crack), (0.02, 0.8, _snaps(0.38, 16, 31))), 2.6)


def loss_f() -> Samples:
    """Explosion that rumbles on while the ship breaks."""
    return mix((0.0, 1.0, drive(_burst(1.3, 5500, 120, 6), 2.4)), (0.18, 0.85, finish(_shattered())))


# The own ship is hit: the start of its explosion, without the pieces that rattle


def _cut_short(samples: Samples, seconds: float) -> Samples:
    """Return the start of a sound, faded out evenly."""
    count = round(seconds * RATE)
    return [value * (1.0 - i / count) for i, value in enumerate(samples[:count])]


def damage_j() -> Samples:
    """Only the explosion, before the ship breaks."""
    return _cut_short(loss_f(), 0.18)


# An enemy explodes where there is air


def blast_b() -> Samples:
    """Dull, more distant."""
    return drive(_burst(0.8, 1700, 120, 11), 1.6)


# In vacuum, the ship may confirm a kill instead


def kill_c() -> Samples:
    """Low click."""
    return click(850, 0.03, 22)


# Shots that a barrier stops


def shield_b() -> Samples:
    """Hard surface."""
    metal = ring(0.06, [(3100, 1.0, 0.05), (4730, 0.6, 0.03)])
    return mix((0.0, 0.6, metal), (0.0, 1.0, click(2600, 0.012, 70)))


# A boss explodes where there is air


def boom_a() -> Samples:
    """One deep explosion that rumbles on."""
    return drive(_burst(2.4, 1800, 70, 71), 2.2)


# The instruments warn


def alarm_a() -> Samples:
    """Two low buzzes."""
    return mix(*[(at, 1.0, _blip(420, 0.11, 2.2)) for at in (0.0, 0.17)])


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


CANDIDATES: dict[str, tuple[Callable[[], Samples], ...]] = {
    "entry": (entry_a,),
    "laser": (laser_l,),
    "lock": (lock_g,),
    "missile": (missile_k,),
    "damage": (damage_j,),
    "loss": (loss_f,),
    "blast": (blast_b,),
    "kill": (kill_c,),
    "shield": (shield_b,),
    "boom": (boom_a,),
    "alarm": (alarm_a,),
}
# The sounds of the game by the names of their files
CHOSEN: dict[str, Callable[[], Samples]] = {
    **{f"laser_{i + 1}": partial(laser_l, 40 + i) for i in range(4)},
    **{f"missile_{count}": partial(missile_k, count) for count in range(1, 7)},
    "lock": lock_g,
    "hit": damage_j,
    "loss": loss_f,
    "blast": blast_b,
    "kill": kill_c,
    "shield": shield_b,
    "boom": boom_a,
    "alarm": alarm_a,
    "entry": entry_a,
}
TITLES = {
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
    "laser_l": "ノイズを絞った、笛に近い音（決定）",
    "entry_a": "低く深い「ゴー」（決定）",
    "lock_g": "素直な「ピ」（決定）",
    "missile_k": "「カチッ」を発射数だけ続ける（決定）",
    "damage_j": "爆発音の出だしだけ（決定）",
    "loss_f": "爆発の余韻に重ねて砕ける（決定）",
    "blast_b": "鈍く遠い（決定）",
    "kill_c": "低いクリック（決定）",
    "shield_b": "硬い面に当たる「キッ」（決定）",
    "boom_a": "深い一発と長い余韻（決定）",
    "alarm_a": "低い「ブッブッ」（決定）",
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
        return mix((0.0, 1.0, once), (0.7, 1.0, once), (1.5, 1.0, finish(loss_f())))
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
