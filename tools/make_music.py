#!/usr/bin/env python3
"""Synthesize the promo's background music: a quiet four-chord pad with a light arpeggio.

    python3 tools/make_music.py --seconds 135 --out _build/promo/music.wav

Deterministic and generated from scratch (no samples, no third-party audio), so the track carries no licence
terms. Mono 22.05 kHz PCM; tools/make_promo.py adds reverb, loudness normalisation and fades with ffmpeg.
Standard library only.
"""
from __future__ import annotations

import argparse
import array
import math
import wave
from pathlib import Path

RATE = 22050
BAR = 4.0
CHORDS = [  # MIDI notes: bass, then pad voices
    (36, [55, 59, 62, 64]),  # Cmaj7
    (33, [52, 55, 60, 64]),  # Am7
    (29, [53, 57, 60, 64]),  # Fmaj7
    (31, [50, 55, 59, 62]),  # G
]


def hz(note: int) -> float:
    return 440.0 * 2 ** ((note - 69) / 12)


def synth(seconds: float) -> array.array:
    n = int(seconds * RATE)
    out = [0.0] * n
    bars = int(math.ceil(seconds / BAR)) + 1
    tail = 1.6
    for b in range(bars):
        bass, pad = CHORDS[b % len(CHORDS)]
        start = int(b * BAR * RATE)
        length = int((BAR + tail) * RATE)
        voices = [(hz(bass), 0.20, 0.0)] + [(hz(p) * d, 0.055, ph) for p in pad
                                            for d, ph in ((0.997, 0.0), (1.003, 1.3))]
        for i in range(length):
            j = start + i
            if j >= n:
                break
            t = i / RATE
            env = min(1.0, t / 1.2) * (1.0 if t < BAR else max(0.0, 1 - (t - BAR) / tail))
            s = 0.0
            for f, a, ph in voices:
                s += a * math.sin(2 * math.pi * f * t + ph)
            out[j] += env * s
        arp = [pad[k] + 12 for k in (0, 1, 2, 3, 2, 1, 0, 1)]
        for k, note in enumerate(arp):
            onset = start + int(k * BAR / len(arp) * RATE)
            f = hz(note)
            for i in range(int(1.4 * RATE)):
                j = onset + i
                if j >= n:
                    break
                t = i / RATE
                out[j] += 0.045 * math.exp(-3.2 * t) * min(1.0, t / 0.01) * (
                    math.sin(2 * math.pi * f * t) + 0.25 * math.sin(4 * math.pi * f * t))
    peak = max(abs(x) for x in out) or 1.0
    return array.array("h", (int(32767 * 0.8 * x / peak) for x in out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(a.out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(synth(a.seconds).tobytes())
    print(f"{a.out}: {a.seconds:.1f} s")


if __name__ == "__main__":
    main()
