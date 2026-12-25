#!/usr/bin/env python3
"""Narration and background music for the promo (tools/make_promo.py --narration <dir>).

    python3 tools/promo_audio.py script                      # narration text, one line per subtitle -> stdout
    python3 tools/promo_audio.py split <tts.mp3> <dir>       # cut a TTS take into <dir>/line_NN.wav + durations.json
    python3 tools/promo_audio.py music <seconds> <out.wav>   # synthesized ambient bed (stdlib only, no samples)

The TTS take is made on ttsmaker.cn (TTSMaker; free output may be used for any lawful purpose, no attribution) from
the `script` text with the paragraph pause set to 2 s, so every line break becomes a >= 1.6 s silence that `split`
cuts on. make_promo.py then re-times each subtitle to its narration line and lengthens a scene when the line needs
more time; mix() lays the lines at their subtitle start times over the music, which ducks under the voice.
"""
from __future__ import annotations

import array
import json
import math
import random
import re
import subprocess
import sys
import wave
from pathlib import Path

# (scene, index of the subtitle in that scene or None for a line without subtitle, text read aloud).
# The read text spells numbers the way they should be spoken; the subtitles keep the page numbers.
LINES = [
    ("open", None, "One trajectory, many worlds."),
    ("open", 0, "Every clip keeps the motion of a recorded robot demonstration; only the world changed."),
    ("problem", 0, "Robot demonstrations are recorded in a single visual world."),
    ("problem", 1, "Change the background, and the policy trained on them fails."),
    ("idea", 0, "ManyWorlds re-renders the source video with a frozen, general video model."),
    ("idea", 1, "Scene, lighting, material, distractors, robot look, object: the actions stay the labels."),
    ("b_droid", 0, "The same pipeline runs on simulated and real robots, from single arms to humanoids."),
    ("c_view", 0, "But looking real is not enough. Here the re-rendering moved the camera,"),
    ("c_kp", 0, "here the arm no longer follows the recorded motion,"),
    ("c_edit", 0, "and here the requested change never happened."),
    ("c_edit", 1, "Kept unchecked, such samples mislabel actions, or add no new world at all."),
    ("verifier", 0, "Four modules, and no generator is trained on robot data."),
    ("verifier", 1, "The Verifier checks camera, motion, objects, robot parts, start state, timing, exposure,"),
    ("verifier", 2, "and a vision-language model checks that the edit was actually done."),
    ("audit", 0, "In an independent human audit, action-incompatible samples drop from 23.9 percent to 3.3 percent."),
    ("gen", 0, "The same checks also choose the generator."),
    ("gen", 1, "The most realistic-looking system is the least usable: 13 percent pass, against 63 percent."),
    ("dataset", 0, "The release: 80,894 verified pairs, from 6,414 simulated and real demonstrations."),
    ("robotwin", 0, "Same test episode: policies trained on source, unverified, and Verified data."),
    ("robotwin", 1, "Over six settings: 38.3 percent success with Verified data, 29.2 percent with unverified data."),
    ("real", 0, "On a real Franka robot, under light, distractors and backgrounds never seen in training:"),
    ("real", 1, "45 percent success with Verified data, against 35.6 percent with unverified data."),
    ("limit", 0, "The scope: appearance coverage, not new behaviors."),
]
# lines that may run on into the following scenes (the four embodiment scenes share one subtitle)
SPANS = {"b_droid"}
SR = 32000


def run(*a: str) -> str:
    """ffmpeg / ffprobe log (stderr)."""
    return subprocess.run(a, check=True, capture_output=True, text=True).stderr


def split(take: Path, out: Path, min_sil: float = 1.2) -> None:
    out.mkdir(parents=True, exist_ok=True)
    log = run("ffmpeg", "-v", "info", "-i", str(take), "-af", f"silencedetect=noise=-42dB:d={min_sil}", "-f", "null", "-")
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", log)]
    total = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                           "csv=p=0", str(take)]))
    # speech segments are the gaps between silences
    cuts, t = [], 0.0
    for s, e in zip(starts, ends):
        if s - t > 0.25:
            cuts.append((t, s))
        t = e
    if total - t > 0.25:
        cuts.append((t, total))
    if len(cuts) != len(LINES):
        raise SystemExit(f"{take}: {len(cuts)} speech segments, expected {len(LINES)} lines "
                         f"(adjust the pause or min_sil): {[(round(a, 2), round(b, 2)) for a, b in cuts]}")
    durs = []
    for i, (a, b) in enumerate(cuts):
        a, b = max(0.0, a - 0.06), min(total, b + 0.12)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", str(take),
                        "-af", "afade=t=in:d=0.02,areverse,afade=t=in:d=0.06,areverse", "-ar", "48000", "-ac", "1",
                        str(out / f"line_{i:02d}.wav")], check=True)
        durs.append(round(b - a, 3))
    (out / "durations.json").write_text(json.dumps({"lines": [list(l) for l in LINES], "durations": durs}, indent=1))
    for (k, j, text), d in zip(LINES, durs):
        print(f"{d:5.2f}s  {k:9s} {text}")


def music(seconds: float, out: Path) -> None:
    """Slow ambient pad (A minor - F - C - G, 6.4 s per chord), a quiet plucked arpeggio and a soft sub bass."""
    n = int(seconds * SR)
    note = lambda m: 440.0 * 2 ** ((m - 69) / 12)
    chords = [[57, 60, 64, 69], [53, 57, 60, 64], [48, 55, 60, 64], [55, 59, 62, 67]]
    bars = [45, 41, 36, 43]
    per = 6.4
    rnd = random.Random(7)
    L, R = array.array("f", bytes(4 * n)), array.array("f", bytes(4 * n))
    # pad: three detuned sines per note, raised-cosine cross-fade between chords
    for c in range(int(seconds / per) + 2):
        t0 = c * per - 1.6
        notes = chords[c % 4]
        i0, i1 = max(0, int(t0 * SR)), min(n, int((t0 + per + 3.2) * SR))
        span = (per + 3.2) * SR
        oscs = [(2 * math.pi * note(m) * (1 + d) / SR, rnd.random() * 6.28, pan)
                for m in notes for d, pan in ((-0.0035, 0.2), (0.0, 0.5), (0.0035, 0.8))]
        for i in range(i0, i1):
            x = (i - t0 * SR) / span
            env = 0.5 - 0.5 * math.cos(2 * math.pi * x) if 0 <= x <= 1 else 0.0
            if env <= 0:
                continue
            sl = sr = 0.0
            for w, ph, pan in oscs:
                v = math.sin(w * i + ph)
                sl += v * (1 - pan)
                sr += v * pan
            L[i] += 0.016 * env * sl
            R[i] += 0.016 * env * sr
        # sub bass on the chord root
        wb = 2 * math.pi * note(bars[c % 4]) / SR
        for i in range(i0, i1):
            x = (i - t0 * SR) / span
            env = 0.5 - 0.5 * math.cos(2 * math.pi * x) if 0 <= x <= 1 else 0.0
            v = 0.05 * env * math.sin(wb * i)
            L[i] += v
            R[i] += v
    # plucked arpeggio, eighth notes at 75 bpm, entering after 4 s
    step = 0.4
    for k in range(int(4 / step), int((seconds - 3) / step)):
        c = int(k * step / per)
        m = chords[c % 4][[0, 2, 1, 3, 2, 1, 3, 2][k % 8]] + 12
        w, i0 = 2 * math.pi * note(m) / SR, int(k * step * SR)
        pan = 0.35 + 0.3 * ((k % 8) / 7)
        for i in range(i0, min(n, i0 + int(1.6 * SR))):
            t = (i - i0) / SR
            v = 0.035 * math.exp(-t * 3.2) * (math.sin(w * i) + 0.25 * math.sin(2 * w * i)) * min(1.0, t * 200)
            L[i] += v * (1 - pan)
            R[i] += v * pan
    raw = out.with_suffix(".raw.wav")
    with wave.open(str(raw), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(array.array("h", (max(-32767, min(32767, int(v * 32767))) for p in zip(L, R) for v in p)).tobytes())
    # room, gentle low-pass, fade in / out
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-af",
                    f"aecho=0.8:0.6:120|260:0.25|0.18,lowpass=f=5200,afade=t=in:d=2.5,afade=t=out:st={seconds - 4}:d=4,"
                    "loudnorm=I=-26:TP=-3", "-ar", "48000", str(out)], check=True)
    raw.unlink()


def mix(video: Path, cues: list[tuple[float, Path]], out: Path, music_wav: Path) -> None:
    """Narration lines at their start times over the music bed; the bed ducks under the voice."""
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                         "csv=p=0", str(video)]))
    args = ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(music_wav)]
    fc = []
    for i, (t, wav) in enumerate(cues):
        args += ["-i", str(wav)]
        fc.append(f"[{i + 2}:a]adelay={int(t * 1000)}:all=1,aformat=sample_rates=48000:channel_layouts=stereo[n{i}]")
    fc.append("".join(f"[n{i}]" for i in range(len(cues))) + f"amix=inputs={len(cues)}:normalize=0,"
              f"apad=whole_dur={dur:.3f},loudnorm=I=-16:TP=-1.5,asplit=2[voice][key]")
    fc.append(f"[1:a]atrim=0:{dur:.3f},volume=1.0[bed]")
    fc.append("[bed][key]sidechaincompress=threshold=0.03:ratio=6:attack=40:release=600[duck]")
    fc.append(f"[voice][duck]amix=inputs=2:normalize=0,afade=t=out:st={dur - 1.5:.3f}:d=1.5,"
              "volume=-0.8dB,alimiter=limit=0.8:level=false[a]")
    args += ["-filter_complex", ";".join(fc), "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
             "-shortest", "-map_metadata", "-1", "-movflags", "+faststart", str(out)]
    subprocess.run(args, check=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "script":
        print("\n".join(t for _, _, t in LINES))
    elif cmd == "split":
        split(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "music":
        music(float(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
