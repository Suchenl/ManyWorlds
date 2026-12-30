#!/usr/bin/env python3
"""RoboTwin rollout clips (Source | Unverified | Verified, same test episode) for the policy chapter of the page.

Input: the per-episode head-camera videos written by policy rollout evaluation scripts, copied to
  _build/robotwin_raw/<task>/mw_vid_<setting>/<arm>-s0/<time>/ep<k>_seed<s>_{success,fail}.mp4
  rsync -a <remote-host>:<eval_dir>/<task>/mw_dp/mw_vid_* _build/robotwin_raw/<task>/   (one call per task)
It publishes only the hand-vetted episodes in VETTED (Verified succeeds, Source fails, and the frames visibly show
it); the Unverified panel is added when that episode was recorded for the Unverified arm. Writes
site_src/assets/media/robotwin/<setting>_<task>.{mp4,jpg}, robotwin_clips.json (picks and every recorded outcome)
and the figure block between <!--RT_CLIPS--> and <!--/RT_CLIPS--> in site_src/index.html.

    python3 tools/make_robotwin_clips.py --sheet _build/review/rt/cands   # look at every strip first
    python3 tools/make_robotwin_clips.py [--raw _build/robotwin_raw] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site_src/assets/media/robotwin"
PAGE = ROOT / "site_src/index.html"
SETTINGS = ["clean", "light", "e5light", "e5bg", "e5app", "randomized"]   # paper order
NAMES = {"clean": "Clean", "light": "Lighting", "e5light": "Strong light", "e5bg": "New background",
         "e5app": "New robot look", "randomized": "Mixed"}
TASKS = ["beat_block_hammer", "click_bell", "lift_pot", "pick_dual_bottles"]
TASK_TEXT = {"beat_block_hammer": "beat the block with the hammer", "click_bell": "click the bell",
             "lift_pot": "lift the pot", "pick_dual_bottles": "pick up both bottles"}
ARMS = [("src", "Source"), ("mwu_e4", "Unverified"), ("mwv_v11", "Verified")]   # paper arms (paired_seed_table.py)
EP = re.compile(r"ep(\d+)_seed(\d+)_(success|fail)\.mp4$")

# The simulator's success flag is not enough: from the head camera several click_bell "successes" show the gripper
# beside the bell. Only episodes whose frames were looked at and visibly match the labels may be published. Review
# candidates with --sheet, then list them here as (setting, task, episode, what the frames show). Strong light is
# not shown: that setting redraws the light every step, so its clips flicker (mean |dY| 22 per frame vs. < 1).
VETTED = [
    ("clean", "pick_dual_bottles", 2, "Verified lifts both bottles; Source knocks the green bottle over"),
    ("light", "beat_block_hammer", 0, "Verified's hammer lands on the block; Source's and Unverified's stay beside it"),
    ("e5bg", "beat_block_hammer", 4, "Verified's hammer comes down on the block; Source's hammer stands off to the side"),
    ("e5app", "lift_pot", 4, "red arms: Verified lifts the pot off the table (shadow separates); Source leaves it"),
    ("randomized", "click_bell", 0, "Verified's gripper presses the silver bell"),
]


def scan(raw: Path) -> dict:
    """(task, setting, arm) -> {episode: (seed, success, path)}; the newest run wins per episode."""
    runs = defaultdict(dict)
    for p in sorted(raw.glob("*/mw_vid_*/*-s0/*/ep*.mp4")):
        m = EP.search(p.name)
        if not m:
            continue
        task, setting, arm = p.parts[-5], p.parts[-4][len("mw_vid_"):], p.parts[-3][:-3]
        runs[(task, setting, arm)][int(m[1])] = (int(m[2]), m[3] == "success", p)
    return runs


def candidates(runs: dict, s: str) -> list:
    out = []
    for t in TASKS:
        src, ver = runs.get((t, s, "src"), {}), runs.get((t, s, "mwv_v11"), {})
        out += [(t, ep, src[ep], ver[ep]) for ep in sorted(set(src) & set(ver)) if ver[ep][1] and not src[ep][1]]
    return out


def duration(p: Path) -> float:
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                          "csv=p=0", str(p)]))


def sheet(runs: dict, out: Path) -> None:
    """One row per candidate: Verified at 40/65/85/100 % of its length, then the last frame of Source (and of
    Unverified when recorded)."""
    out.mkdir(parents=True, exist_ok=True)
    for s in SETTINGS:
        for t, ep, src, ver in candidates(runs, s):
            d = duration(ver[2])
            ins = sum([["-ss", f"{max(0, d * f - 0.07):.2f}", "-i", str(ver[2])] for f in (0.4, 0.65, 0.85, 1.0)], [])
            ins += ["-sseof", "-0.2", "-i", str(src[2])]
            unv = runs.get((t, s, "mwu_e4"), {}).get(ep)
            if unv:
                ins += ["-sseof", "-0.2", "-i", str(unv[2])]
            n = 6 if unv else 5
            fc = "".join(f"[{i}:v]trim=end_frame=1,scale=400:-2[f{i}];" for i in range(n)) + \
                 "".join(f"[f{i}]" for i in range(n)) + f"hstack=inputs={n}"
            name = f"{s}__{t}__ep{ep}" + (f"__unv_{'ok' if unv[1] else 'fail'}" if unv else "")
            subprocess.run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", fc, "-frames:v", "1",
                            str(out / f"{name}.jpg")], check=True)
            print(out / f"{name}.jpg")


def compose(videos: list[Path], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(videos)
    # pad the shorter rollouts with their last frame so all panels end together; 320x240 panels stay at native size
    # for three panels (no upscaling blur), two panels are scaled to the same 960 px width
    fc = "".join(f"[{i}:v]tpad=stop_mode=clone:stop_duration=30[p{i}];" for i in range(n)) + \
         "".join(f"[p{i}]" for i in range(n)) + f"hstack=inputs={n},scale=960:-2:flags=lanczos,format=yuv420p[v]"
    dur = max(duration(p) for p in videos)
    subprocess.run(["ffmpeg", "-v", "error", "-y", *sum([["-i", str(p)] for p in videos], []), "-filter_complex", fc,
                    "-map", "[v]", "-t", f"{dur + 0.5:.2f}", "-c:v", "libx264", "-crf", "21", "-preset", "slow",
                    "-movflags", "+faststart", "-an", "-map_metadata", "-1", str(out)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.6", "-i", str(out), "-frames:v", "1", "-q:v", "3",
                    str(out.with_suffix(".jpg"))], check=True)


def figure(key: str, s: str, t: str, panels: list[tuple[str, bool]]) -> str:
    n = len(panels)
    labels = "".join(f'<span class="sl p{n}-{i}">{name} · {"✓ success" if ok else "✗ fail"}</span>'
                     for i, (name, ok) in enumerate(panels))
    return (f'          <figure><div class="sv"><video controls muted loop playsinline preload="none" '
            f'poster="assets/media/robotwin/{key}.jpg" src="assets/media/robotwin/{key}.mp4"></video>{labels}</div>'
            f'<figcaption><b>{NAMES[s]}</b> · {TASK_TEXT[t]}</figcaption></figure>\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "_build/robotwin_raw")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--sheet", type=Path, help="write candidate review strips here and exit")
    a = ap.parse_args()
    runs = scan(a.raw)
    if a.sheet:
        return sheet(runs, a.sheet)
    rec = {"picks": {}, "recorded_success": {
        s: {t: {arm: [int(v[1]) for _, v in sorted(runs.get((t, s, arm), {}).items())] for arm, _ in ARMS}
            for t in TASKS} for s in SETTINGS}}
    figs = []
    for s, t, ep, note in VETTED:
        got = {arm: runs.get((t, s, arm), {}).get(ep) for arm, _ in ARMS}
        if not (got["mwv_v11"] and got["mwv_v11"][1] and got["src"] and not got["src"][1]):
            raise SystemExit(f"{s} {t} ep{ep}: not a Verified-success / Source-fail pair in --raw")
        arms = [(arm, name) for arm, name in ARMS if got[arm]]
        key = f"{s}_{t}"
        rec["picks"][key] = {"setting": s, "task": t, "episode": ep, "env_seed": got["mwv_v11"][0], "frames": note,
                             **{f"{arm}_success": got[arm][1] for arm, _ in arms},
                             **{f"{arm}_video": str(got[arm][2].relative_to(a.raw)) for arm, _ in arms}}
        print(f"{key:30s} ep{ep} " + " ".join(f"{name}={'ok' if got[arm][1] else 'fail'}" for arm, name in arms))
        figs.append(figure(key, s, t, [(name, got[arm][1]) for arm, name in arms]))
        if not a.dry_run:
            compose([got[arm][2] for arm, _ in arms], OUT / f"{key}.mp4")
    if a.dry_run:
        return
    for f in OUT.glob("*.mp4"):
        if f.stem not in rec["picks"]:
            f.unlink()
            f.with_suffix(".jpg").unlink(missing_ok=True)
    (OUT / "robotwin_clips.json").write_text(json.dumps(rec, indent=1) + "\n")
    page = PAGE.read_text()
    i, j = page.index("<!--RT_CLIPS-->\n") + len("<!--RT_CLIPS-->\n"), page.index("          <!--/RT_CLIPS-->")
    PAGE.write_text(page[:i] + "".join(figs) + page[j:])


if __name__ == "__main__":
    main()
