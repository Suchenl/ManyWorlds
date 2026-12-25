#!/usr/bin/env python3
"""Render the ManyWorlds promo videos (long, short; public and anonymous closing cards).

    python3 tools/make_promo.py [--out _build/promo] [--chrome <path>] [--only <scene,...>] [--narration <dir>]

Dark full-bleed layout with burned-in English subtitles; with --narration (see tools/promo_audio.py) an English
voice-over over a synthesized music bed, and each subtitle re-timed to its spoken line. Every scene is a dark base, page clips from
site/assets/media placed with ffmpeg, and text layers rendered by headless Chrome as transparent 1920x1080 PNGs that
fade and slide in at their own times; counters are short PNG sequences. All numbers are the page / paper numbers.
Outputs <out>/manyworlds_{long,short}_{public,anonymous}.mp4 (H.264, 30 fps, silent, no container metadata) and
<out>/manyworlds_promo_poster.png. --only renders just the named scenes into <out>/work/seg (for review).
Needs ffmpeg and Chrome; reads site_src/data/media.json and the built site/ for the clips.
"""
from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
from pathlib import Path

import promo_audio

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
SRC = ROOT / "site_src"
W, H, FPS = 1920, 1080, 30
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
BG = "0x070b18"
FAMILY_LABEL = {"source": "Source", "scene": "Scene", "lighting": "Lighting", "material": "Material",
                "clutter": "Distractors", "robot_appearance": "Robot look", "object": "Object"}

CSS = """
*{box-sizing:border-box;margin:0}html,body{background:transparent}
body{width:1920px;height:1080px;overflow:hidden;position:relative;color:#fff;
font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","Helvetica Neue",Arial,sans-serif}
.k{position:absolute;font-size:24px;font-weight:700;letter-spacing:.16em;text-transform:uppercase;color:#7dd3fc}
.t{position:absolute;font-size:60px;font-weight:800;letter-spacing:-.02em;line-height:1.08}
.p{position:absolute;font-size:30px;line-height:1.4;color:#cbd5e1}
.grad{background:linear-gradient(90deg,#60a5fa,#a78bfa 45%,#f472b6 75%,#fb923c);-webkit-background-clip:text;color:transparent}
.sub{position:absolute;left:50%;bottom:44px;transform:translateX(-50%);max-width:1640px;text-align:center;
font-size:34px;line-height:1.3;font-weight:500;white-space:nowrap;color:#fff;background:rgba(2,6,23,.78);padding:12px 28px;border-radius:14px}
.lab{position:absolute;font-size:22px;font-weight:700;padding:4px 12px;border-radius:8px;background:rgba(2,6,23,.72);color:#fff;white-space:nowrap}
.ok{color:#4ade80}.bad{color:#f87171}.mut{color:#94a3b8}
.badge{position:absolute;font-size:34px;font-weight:800;padding:10px 22px;border-radius:12px}
.badge.r{background:#dc2626;color:#fff}.badge.g{background:#16a34a;color:#fff}
.frame{position:absolute;border:5px solid #ef4444;border-radius:6px}
.card{position:absolute;width:390px;height:250px;border-radius:22px;background:#0f172a;border:2px solid #334155;padding:26px 26px}
.card h3{font-size:34px;font-weight:800;margin-bottom:12px}.card p{font-size:24px;line-height:1.38;color:#cbd5e1}
.card.v{border-color:#a78bfa;background:#1e1b4b}
.arrow{position:absolute;font-size:56px;color:#64748b}
.chip{position:absolute;font-size:28px;font-weight:700;padding:12px 22px;border-radius:999px;background:#052e16;border:2px solid #22c55e;color:#bbf7d0}
.banner{position:absolute;left:160px;right:160px;text-align:center;font-size:40px;font-weight:800;color:#fff}
.center{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center}
.num{font-size:170px;font-weight:850;letter-spacing:-.04em;line-height:1}
.stat{position:absolute;text-align:left}.stat b{display:block;font-size:92px;font-weight:850;letter-spacing:-.03em;line-height:1}
.stat span{font-size:28px;color:#cbd5e1}
.pill{position:absolute;font-size:30px;font-weight:700;padding:12px 24px;border-radius:14px;background:rgba(15,23,42,.85);border:2px solid #334155}
"""


def page(body: str) -> str:
    return f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"


def esc(s: str) -> str:
    return html.escape(s, quote=False)


def sub(text: str) -> str:
    return f"<div class='sub'>{esc(text)}</div>"


def at(x: int, y: int, cls: str, inner: str, extra: str = "") -> str:
    return f"<div class='{cls}' style='left:{x}px;top:{y}px;{extra}'>{inner}</div>"


class Scene:
    """dur seconds; vids: dict(src, x, y, w, h, crop=None, dim=0, ss=0); layers: (html, t0, t1|None, slide px)."""

    def __init__(self, key: str, dur: float):
        self.key, self.dur, self.vids, self.layers, self.seqs = key, dur, [], [], []

    def vid(self, src: str, x: int, y: int, w: int, h: int, crop: str | None = None, dim: float = 0, ss: float = 0):
        self.vids.append(dict(src=src, x=x, y=y, w=w, h=h, crop=crop, dim=dim, ss=ss))
        return self

    def layer(self, body: str, t0: float = 0, t1: float | None = None, slide: int = 18):
        self.layers.append((body, t0, t1, slide))
        return self

    def subs(self, *items: tuple[float, float, str]):
        for t0, t1, text in items:
            self.layer(sub(text), t0, t1, 0)
        return self

    def seq(self, frames: list[str], t0: float):
        self.seqs.append((frames, t0))
        return self


def media() -> dict:
    return json.loads((SRC / "data/media.json").read_text())


def cell_labels(v: dict, x: int, y: int, w: int, h: int, labels: list[str]) -> str:
    cols, rows = v.get("cols", 1), v.get("rows", 1)
    cw, ch = w / cols, h / rows
    return "".join(at(int(x + (i % cols) * cw + 10), int(y + (i // cols) * ch + 10), "lab", esc(lab))
                   for i, lab in enumerate(labels) if lab)


def fit_w(v: dict, w: int) -> tuple[int, int]:
    return w // 2 * 2, int(w * v["h"] / v["w"]) // 2 * 2


def wall(sc: Scene, items: list[dict], cols: int, rows: int, dim: float):
    cw, ch = W // cols, H // rows
    for i, g in enumerate(items[: cols * rows]):
        v = g["video"]
        half = v["w"] // 2
        crop = f"crop={half}:{v['h']}:{half}:0,scale={cw}:{ch}:force_original_aspect_ratio=increase,crop={cw}:{ch}"
        sc.vid(v["src"], (i % cols) * cw, (i // cols) * ch, cw, ch, crop=crop, dim=dim, ss=(i * 0.7) % 4)


def pick_wall(gallery: list[dict], n: int, offset: int) -> list[dict]:
    """Round-robin over datasets so neighbouring cells differ."""
    by: dict[str, list[dict]] = {}
    for g in gallery:
        by.setdefault(g["dataset"], []).append(g)
    keys, out, k = sorted(by), [], 0
    while len(out) < n + offset:
        for d in keys:
            if k < len(by[d]):
                out.append(by[d][k])
        k += 1
    return out[offset:offset + n]


def build(kind: str) -> tuple[dict[str, Scene], list[str], list[str]]:
    m = media()
    hero = {(h["dataset"], h["embodiment"]): h for h in m["hero"]}
    rej = {}
    for r in m["rejected"]:
        rej.setdefault(r["reason"], r)
    S: dict[str, Scene] = {}

    # 1. cold open: wall of released re-renderings
    sc = S.setdefault("open", Scene("open", 8))
    wall(sc, pick_wall(m["gallery"], 12, 0), 4, 3, 0.55)
    sc.layer("<div class='center' style='padding-bottom:120px'><div class='t' style='position:static;font-size:118px;letter-spacing:-.035em'>"
             "One Trajectory, <span class='grad'>Many Worlds</span></div>"
             "<div class='p' style='position:static;margin-top:28px;font-size:38px;color:#e2e8f0'>"
             "Scaling robot video–action data with quality-aware generative re-rendering</div></div>", 0.8)
    sc.subs((2.6, 8, "Every clip keeps the motion of a recorded robot demonstration; only the world changed."))

    # 2. the problem: one visual world
    # Source policy, lift_pot test episode 0 (the new-background setting reuses the Clean seed list, so the scene layout
    # is drawn from the same seed): it grasps and lifts the pot in the demonstration world, and on the new background its grippers
    # never close on the handles (checked frame by frame)
    raw = ROOT / "_build/robotwin_raw/lift_pot"
    ok = sorted((raw / "mw_vid_clean/src-s0").glob("*/ep00_seed100000_success.mp4"))[-1]
    bad = sorted((raw / "mw_vid_e5bg/src-s0").glob("*/ep00_seed100000_fail.mp4"))[-1]
    sc = S.setdefault("problem", Scene("problem", 9))
    sc.vid(str(ok), 90, 330, 500, 375)
    sc.vid(str(bad), 610, 330, 500, 375)
    sc.layer(at(102, 342, "lab", "Demonstration world · <span class='ok'>✓ lifts the pot</span>")
             + at(622, 342, "lab", "New background · <span class='bad'>✗ never grasps</span>"), 0.3, None, 0)
    sc.layer(at(610, 330, "frame", "", "width:500px;height:375px"), 2.2, None, 0)
    sc.layer(at(90, 730, "p", "Same policy and test seed, with a new background and table.", "width:1020px;font-size:26px"), 1.0)
    sc.layer(at(1150, 210, "k", "The problem") + at(1150, 256, "t", "A demonstration covers one visual world", "width:640px")
             + at(1150, 500, "p", "Diffusion Policy trained on the 50 recorded RoboTwin demonstrations, tested on a new background.",
                  "width:620px"), 0.4)
    sc.layer(at(1150, 700, "stat", "<b class='bad'>0.0%</b><span>success on new backgrounds<br>(four tasks, 600 episodes)</span>"), 2.2)
    sc.subs((0.6, 4.6, "Robot demonstrations are recorded in a single visual world."),
            (4.8, 9, "Change the background, and the policy trained on them fails."))

    # 3. the idea: same actions, six worlds
    h = hero[("RoboCasa", "Franka Panda (PandaOmron)")]
    v = h["video"]; vw, vh = fit_w(v, 1680)
    x0, y0 = (W - vw) // 2, 190
    sc = S.setdefault("idea", Scene("idea", 11))
    sc.vid(v["src"], x0, y0, vw, vh)
    labels = [FAMILY_LABEL[p] for p in h["panels"]]
    sc.layer(cell_labels(v, x0, y0, vw, vh, labels), 0.6, None, 0)
    cw, ch = vw // 4, vh // 2
    sc.layer(at(x0 + 3 * cw + 24, y0 + ch + 34, "p", "<b style='color:#fff'>Recorded actions reused unchanged</b><br>"
                "Frozen general video model<br>No training on robot data", f"width:{cw - 40}px;font-size:26px"), 1.4)
    sc.layer(at(x0, 70, "k", "The idea") + at(x0, 104, "t", "Same actions, six new worlds", "font-size:56px"), 0.3)
    sc.subs((0.8, 5.6, "ManyWorlds re-renders the source video with a frozen, general video model."),
            (5.8, 11, "Scene, lighting, material, distractors, robot look, object: the actions stay the labels."))

    # 4. breadth: four embodiments, real and simulated
    for i, (key, ds, emb) in enumerate([("b_droid", "DROID", "Franka + Robotiq"), ("b_agibot", "AgiBot World", "AgiBot G1"),
                                        ("b_galaxea", "Galaxea Open-World", "Galaxea R1 Lite"),
                                        ("b_coin", "RoboCOIN", "Unitree G1 humanoid")]):
        h = hero[(ds, emb)]; v = h["video"]; vw, vh = fit_w(v, 1800)
        x0, y0 = (W - vw) // 2, max(190, (H - vh) // 2 - 10)
        sc = S.setdefault(key, Scene(key, 3.2))
        sc.vid(v["src"], x0, y0, vw, vh, ss=1.0)
        sc.layer(cell_labels(v, x0, y0, vw, vh, [FAMILY_LABEL[p] for p in h["panels"]]), 0, None, 0)
        sc.layer(at(60, 70, "k", "Real and simulated · 25 embodiments")
                 + at(60, 104, "t", f"{esc(ds)} · {esc(emb)}", "font-size:52px"), 0, None, 0)
        sc.layer(at(x0 + 3 * (vw // 4) + 20, y0 + vh // 2 + 24, "p", esc(h["task"][:80]),
                    f"width:{vw // 4 - 36}px;font-size:22px"), 0, None, 0)
        sc.subs((0, 3.2, "The same pipeline runs on simulated and real robots, from single arms to humanoids."))

    # 5. the catch: rejected candidates
    catch = [("c_view", "view", "Rejected · the camera moved",
              "But looking real is not enough. Here the re-rendering moved the camera,"),
             ("c_kp", "keypoints", "Rejected · the robot motion changed",
              "here the arm no longer follows the recorded motion,"),
             ("c_edit", "edit", "Rejected · the requested edit was never done",
              "and here the requested change never happened.")]
    for key, reason, badge, text in catch:
        # the badge sits under the video and must stay above the subtitle band (y >= 960)
        r = rej[reason]; v = r["video"]; vw, vh = fit_w(v, min(1760, int(560 * v["w"] / v["h"])))
        x0, y0 = (W - vw) // 2, 300
        sc = S.setdefault(key, Scene(key, 5.6))
        sc.vid(v["src"], x0, y0, vw, vh)
        sc.layer(at(x0 + 12, y0 + 12, "lab", "Source") + at(x0 + vw // 2 + 12, y0 + 12, "lab", "Re-rendered candidate"), 0, None, 0)
        sc.layer(at(x0 + vw // 2, y0, "frame", "", f"width:{vw // 2}px;height:{vh}px"), 1.0, None, 0)
        sc.layer(at(x0, 92, "k", "The catch") + at(x0, 126, "t", "Plausible is not usable", "font-size:56px"), 0, None, 0)
        sc.layer(at(x0 + vw // 2, y0 + vh + 26, "badge r", esc(badge)), 1.0)
        if reason == "edit":
            sc.layer(at(x0, 214, "p", "Requested: “" + esc(r["edit"].split(". ")[0].rstrip(".")) + ".”",
                        f"width:{vw}px;font-size:28px;color:#fde68a"), 0.3)
        sc.subs((0.2, 5.6, text)) if reason != "edit" else sc.subs((0.2, 3.2, text), (3.3, 5.6, "Kept unchecked, such samples mislabel actions, or add no new world at all."))

    # 6. the Verifier
    sc = S.setdefault("verifier", Scene("verifier", 14))
    sc.layer(at(130, 80, "k", "Method") + at(130, 114, "t", "A training-free pipeline with a Verifier at its core", "font-size:54px"), 0.2)
    cards = [("Evidence Extractor", "Segments robot and object, tracks keypoints in the source video."),
             ("Proposer", "Writes edit requests: six families × three strengths."),
             ("Generator", "Frozen MiniMax-H3-turbo; the actions bypass generation."),
             ("Verifier", "Compares every candidate with its own source.")]
    for i, (name, text) in enumerate(cards):
        x = 130 + i * 445
        sc.layer(at(x, 250, "card" + (" v" if name == "Verifier" else ""), f"<h3>{name}</h3><p>{esc(text)}</p>"), 0.7 + i * 0.9)
        if i:
            sc.layer(at(x - 52, 335, "arrow", "→"), 0.6 + i * 0.9, None, 0)
    checks = ["Camera", "Robot motion", "Object", "Ghost parts", "Start state", "Temporal", "Exposure", "Edit done (VLM)"]
    for i in range(len(checks)):
        chips = "".join(f"<span class='chip' style='position:static;{'' if j == i else 'visibility:hidden'}'>✓ {esc(c)}</span>"
                        for j, c in enumerate(checks))
        sc.layer("<div style='position:absolute;left:130px;right:130px;top:590px;display:flex;flex-wrap:wrap;gap:18px 20px'>"
                 + chips + "</div>", 4.8 + i * 0.35, None, 10)
    sc.layer(at(0, 780, "banner", "Released only if every applicable check passes.<br>"
                "<span class='mut' style='font-size:32px;font-weight:600'>Missing evidence never counts as a pass.</span>"), 8.3)
    sc.subs((0.6, 4.6, "Four modules, and no generator is trained on robot data."),
            (4.8, 9.4, "The Verifier checks camera, motion, objects, robot parts, start state, timing, exposure,"),
            (9.6, 14, "and a vision–language model checks that the edit was actually done."))

    # 7. human audit counter
    sc = S.setdefault("audit", Scene("audit", 7.5))
    frames = []
    n = 40
    for i in range(n + 1):
        val = 23.9 + (3.3 - 23.9) * (1 - (1 - i / n) ** 3)
        col = "#4ade80" if i == n else "#e2e8f0"
        frames.append(page("<div class='center' style='padding-bottom:80px'><div class='num'><span class='mut'>23.9%</span>"
                           f" <span class='mut'>→</span> <span style='color:{col}'>{val:.1f}%</span></div></div>"))
    sc.seq(frames, 1.2)
    sc.layer("<div class='center' style='padding-top:300px'><div class='p' style='position:static;font-size:38px'>"
             "human-judged action-incompatible rate · before → after verification</div></div>", 0.6)
    sc.layer(at(0, 200, "banner", "<span class='k' style='position:static'>Independent human audit</span>"), 0.2, None, 0)
    sc.subs((0.6, 7.5, "In an independent human audit, action-incompatible samples drop from 23.9% to 3.3%."))

    # 8. choosing the generator
    b = m["bench"][0]; v = b["video"]; vw, vh = fit_w(v, 1420)
    x0, y0 = 100, 250
    sc = S.setdefault("gen", Scene("gen", 10))
    sc.vid(v["src"], x0, y0, vw, vh)
    names = [p.replace(" (action-track input)", "").replace("Robot-only rendering", "Robot-only input") for p in b["panels"]]
    sc.layer(cell_labels(v, x0, y0, vw, vh, names), 0.3, None, 0)
    sc.layer(at(120, 92, "k", "Choosing the generator") + at(120, 126, "t", "Every generator, one set of checks", "font-size:56px"), 0)
    sc.layer(at(1580, 300, "stat", "<b class='ok' style='font-size:76px'>63.0%</b><span>MiniMax-H3<br>passes</span>"), 3.0)
    sc.layer(at(1580, 560, "stat", "<b class='bad' style='font-size:76px'>13.0%</b><span>RoboTransfer,<br>most realistic-<br>looking</span>"), 4.0)
    sc.subs((0.4, 5, "The same checks also choose the generator."),
            (5.2, 10, "The most realistic-looking system is the least usable: 13.0% pass, against 63.0%."))

    # 9. the dataset
    sc = S.setdefault("dataset", Scene("dataset", 10))
    wall(sc, pick_wall(m["gallery"], 12, 12), 4, 3, 0.72)
    frames = []
    for i in range(46):
        val = round(80894 * (1 - (1 - i / 45) ** 3))
        frames.append(page(f"<div class='center' style='padding-bottom:260px'><div class='num' style='font-size:190px'>{val:,}</div></div>"))
    sc.seq(frames, 0.9)
    sc.layer(at(0, 150, "banner", "<span class='k' style='position:static'>ManyWorlds-Dataset-81K</span>"), 0.3, None, 0)
    sc.layer("<div class='center' style='padding-top:40px'><div class='p' style='position:static;font-size:40px;color:#fff'>"
             "verified video–action pairs</div></div>", 0.9)
    for i, (x, txt) in enumerate([(230, "6,414 source demonstrations"), (760, "25 embodiments"), (1150, "6 world families × 3 strengths")]):
        sc.layer(at(x, 640, "pill", txt), 2.6 + i * 0.4)
    sc.subs((0.9, 10, "The release: 80,894 verified pairs, from 6,414 simulated and real demonstrations."))

    # 10. policies: RoboTwin, same test episode
    clips = json.loads((SRC / "assets/media/robotwin/robotwin_clips.json").read_text())["picks"]
    names = {"clean": "Clean", "light": "Lighting", "e5light": "Strong light", "e5bg": "New background",
             "e5app": "New robot look", "randomized": "Mixed"}
    tasks = {"beat_block_hammer": "beat the block with the hammer", "click_bell": "click the bell",
             "lift_pot": "lift the pot", "pick_dual_bottles": "pick up both bottles"}
    rows, seen = [], set()   # up to three picks, one per task, in page order
    for k, p in clips.items():
        if p["task"] not in seen and len(rows) < 3:
            rows.append((k, p)); seen.add(p["task"])
    sc = S.setdefault("robotwin", Scene("robotwin", 14))
    gx, gy, ch = 60, 190, 250
    for i, (k, p) in enumerate(rows):
        y = gy + i * ch
        arms = [(a, n) for a, n in (("src", "Source"), ("mwu_e4", "Unverified"), ("mwv_v11", "Verified")) if f"{a}_success" in p]
        cw = 320 * len(arms)   # native 320x240 panels, never stretched
        sc.vid(f"assets/media/robotwin/{k}.mp4", gx, y, cw, 240)
        pw = 320
        sc.layer("".join(at(gx + j * pw + 8, y + 8, "lab", f"{n} <span class='{'ok' if p[a + '_success'] else 'bad'}'>"
                            f"{'✓' if p[a + '_success'] else '✗'}</span>") for j, (a, n) in enumerate(arms)), 0.4, None, 0)
        sc.layer(at(gx + 990, y + 70, "p", f"<b style='color:#e2e8f0'>{names[p['setting']]}</b><br>{tasks[p['task']]}",
                    "width:440px;font-size:28px"), 0.4, None, 0)
    sc.layer(at(gx, 60, "k", "Does it help? · RoboTwin 2.0, Diffusion Policy")
             + at(gx, 94, "t", "Same test episode, three training sets", "font-size:50px"), 0)
    sc.layer(at(1580, 230, "stat", "<b class='ok' style='font-size:72px'>38.3%</b><span>Verified</span>")
             + at(1580, 410, "stat", "<b style='font-size:72px;color:#e2e8f0'>29.2%</b><span>Unverified,<br>same pool</span>")
             + at(1580, 620, "stat", "<b class='mut' style='font-size:72px'>15.6%</b><span>Source only</span>"), 6.5)
    sc.layer(at(1580, 800, "p", "six settings,<br>600 episodes<br>per cell", "font-size:22px"), 6.5)
    sc.subs((0.4, 6.8, "Same test episode: policies trained on source, unverified, and Verified data."),
            (7.0, 14, "Over six settings: 38.3% success with Verified data, 29.2% with unverified data."))

    # 11. real robot
    sc = S.setdefault("real", Scene("real", 12))
    for i, (src, lab) in enumerate([("assets/media/real/flashlight_cups.mp4", "Phone flashlight and paper cups"),
                                    ("assets/media/real/black_table.mp4", "Black table instead of the blue cloth")]):
        y = 200 + i * 430
        sc.vid(src, 100, y, 1120, 420)
        sc.layer(at(112, y + 12, "lab", esc(lab)), 0.3, None, 0)
    sc.layer(at(100, 70, "k", "Real robot · Franka FR3") + at(100, 104, "t", "Unseen light, distractors and backgrounds", "font-size:50px"), 0)
    sc.layer(at(1320, 300, "stat", "<b class='ok'>45.0%</b><span>Verified</span>")
             + at(1320, 500, "stat", "<b style='color:#e2e8f0'>35.6%</b><span>Unverified</span>")
             + at(1320, 700, "p", "2 tasks × 10 trials × 3 policies<br>per condition; clips at 4× speed", "font-size:24px"), 3.0)
    sc.subs((0.4, 6, "On a real Franka robot, under light, distractors and backgrounds never seen in training:"),
            (6.2, 12, "45.0% success with Verified data, against 35.6% with unverified data."))

    # 12. scope
    sc = S.setdefault("limit", Scene("limit", 5.5))
    sc.layer("<div class='center'><div class='t' style='position:static;font-size:76px'>Appearance coverage, not new behaviors</div>"
             "<div class='p' style='position:static;margin-top:30px;font-size:36px;max-width:1400px'>Reusing recorded actions cannot add "
             "new motions or geometry: camera-pose and table-height shifts gain nothing over 2D augmentation.</div></div>", 0.3)
    sc.subs((0.5, 5.5, "The scope: appearance coverage, not new behaviors."))

    # 13. end card
    sc = S.setdefault("end", Scene("end", 5))
    tail = ("<div class='p' style='position:static;margin-top:30px;font-size:40px'>Anonymous CVPR 2027 submission</div>"
            "<div class='p' style='position:static;margin-top:14px;font-size:32px' >Details in the supplementary appendix.</div>"
            if kind == "anonymous" else
            "<div class='p' style='position:static;margin-top:30px;font-size:40px'>Paper, dataset and more videos on the project page</div>")
    sc.layer("<div class='center'><div class='t' style='position:static;font-size:130px;letter-spacing:-.035em'>"
             f"Many<span class='grad'>Worlds</span></div>{tail}</div>", 0.3)

    long = ["open", "problem", "idea", "b_droid", "b_agibot", "b_galaxea", "b_coin", "c_view", "c_kp", "c_edit",
            "verifier", "audit", "gen", "dataset", "robotwin", "real", "limit", "end"]
    short = ["open", "idea", "c_view", "c_kp", "audit", "dataset", "robotwin", "end"]
    return S, long, short


def narrate(S: dict[str, Scene], ndir: Path) -> dict[str, list[tuple[float, Path]]]:
    """Re-time subtitles to the narration lines in ndir (tools/promo_audio.py split); return per-scene voice cues."""
    meta = json.loads((ndir / "durations.json").read_text())
    if [l[2] for l in meta["lines"]] != [l[2] for l in promo_audio.LINES]:
        raise SystemExit(f"{ndir} was cut from a different narration script; re-run promo_audio.py split")
    cues: dict[str, list[tuple[float, Path]]] = {}
    cursor: dict[str, float] = {}
    for i, ((key, j, _), d) in enumerate(zip(promo_audio.LINES, meta["durations"])):
        sc, wav = S[key], ndir / f"line_{i:02d}.wav"
        subs = [n for n, l in enumerate(sc.layers) if l[0].startswith("<div class='sub'>")]
        if j is None:
            t = cursor.get(key, 0.4)
        else:
            n = subs[j]
            body, t0, t1, slide = sc.layers[n]
            t = t0 if key in promo_audio.SPANS else max(t0, cursor.get(key, 0.0))
            end = t + d
            last = j == len(subs) - 1
            if key not in promo_audio.SPANS:
                sc.dur = max(sc.dur, round(end + 0.7, 2)) if last else sc.dur
                t1 = max(t1 or sc.dur, end + 0.35)
                if last and t1 >= sc.dur - 0.3:
                    t1 = sc.dur
            sc.layers[n] = (body, t, t1, slide)
        cues.setdefault(key, []).append((round(t, 3), wav))
        cursor[key] = t + d + 0.35
    return cues


def shot(html_text: str, png: Path, chrome: str) -> None:
    hp = png.with_suffix(".html")
    hp.write_text(page(html_text) if not html_text.startswith("<!doctype") else html_text)
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={W},{H}",
                    "--default-background-color=00000000", "--allow-file-access-from-files",
                    f"--screenshot={png}", hp.as_uri()], check=True, capture_output=True)
    hp.unlink()


def segment(sc: Scene, work: Path, chrome: str) -> Path:
    d = work / sc.key
    d.mkdir(parents=True, exist_ok=True)
    args = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={BG}:s={W}x{H}:r={FPS}:d={sc.dur}"]
    fc, last, n = [], "0:v", 1
    for i, v in enumerate(sc.vids):
        args += ["-stream_loop", "-1", "-ss", str(v["ss"]), "-i", str(SITE / v["src"])]
        chain = f"[{n}:v]fps={FPS},setpts=PTS-STARTPTS"
        chain += f",{v['crop']}" if v["crop"] and "scale=" in v["crop"] else (f",{v['crop']},scale={v['w']}:{v['h']}:flags=lanczos"
                                                                            if v["crop"] else f",scale={v['w']}:{v['h']}:flags=lanczos")
        chain += ",setsar=1" + (f",eq=brightness={-v['dim'] * 0.42:.3f}:saturation={1 - v['dim'] * 0.85:.3f}" if v["dim"] else "")
        fc.append(chain + f"[v{i}]")
        fc.append(f"[{last}][v{i}]overlay={v['x']}:{v['y']}:shortest=0:eof_action=repeat[b{i}]")
        last, n = f"b{i}", n + 1
    for j, (body, t0, t1, slide) in enumerate(sc.layers):
        png = d / f"layer{j:02d}.png"
        shot(body, png, chrome)
        args += ["-loop", "1", "-framerate", str(FPS), "-t", str(sc.dur), "-i", str(png)]
        f = f"[{n}:v]format=rgba,fade=in:st={t0}:d=0.45:alpha=1"
        if t1 is not None and t1 < sc.dur:
            f += f",fade=out:st={max(t0, t1 - 0.3)}:d=0.3:alpha=1"
        fc.append(f + f"[l{j}]")
        y = f"'if(lt(t,{t0}),{slide},max(0,{slide}-{slide}*(t-{t0})/0.45))'" if slide else "0"
        fc.append(f"[{last}][l{j}]overlay=0:{y}:eval=frame:shortest=0[c{j}]")
        last, n = f"c{j}", n + 1
    for k, (frames, t0) in enumerate(sc.seqs):
        sd = d / f"seq{k}"
        sd.mkdir(exist_ok=True)
        for i, fr in enumerate(frames):
            shot(fr, sd / f"f{i:03d}.png", chrome)
        args += ["-framerate", str(FPS), "-i", str(sd / "f%03d.png")]
        fc.append(f"[{n}:v]format=rgba,setpts=PTS-STARTPTS+{t0}/TB[s{k}]")
        fc.append(f"[{last}][s{k}]overlay=0:0:eof_action=repeat:enable='gte(t,{t0})'[q{k}]")
        last, n = f"q{k}", n + 1
    fc.append(f"[{last}]fade=in:st=0:d=0.3,fade=out:st={sc.dur - 0.3}:d=0.3,format=yuv420p[out]")
    out = work / "seg" / f"{sc.key}.mp4"
    out.parent.mkdir(exist_ok=True)
    args += ["-filter_complex", ";".join(fc), "-map", "[out]", "-t", str(sc.dur), "-an", "-c:v", "libx264", "-crf", "19",
             "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(FPS), str(out)]
    subprocess.run(args, check=True)
    return out


def concat(paths: list[Path], out: Path) -> None:
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p}'\n" for p in paths))
    # re-encoded at CRF 26 so the long cut stays near 18 MB (the supplementary zip has a 100 MB cap)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264",
                    "-crf", "26", "-preset", "slow", "-pix_fmt", "yuv420p", "-an", "-map_metadata", "-1",
                    "-fflags", "+bitexact", "-flags:v", "+bitexact", "-movflags", "+faststart", str(out)], check=True)
    lst.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "_build/promo")
    ap.add_argument("--chrome", default=CHROME)
    ap.add_argument("--only", help="comma-separated scene keys; render only these segments")
    ap.add_argument("--reuse", action="store_true", help="with --only: reuse the other existing segments and assemble")
    ap.add_argument("--narration", type=Path, help="dir from promo_audio.py split: voice-over + music; subtitles re-timed")
    a = ap.parse_args()
    a.out = a.out.resolve()
    work = a.out / "work"
    if work.exists() and not a.only and not a.reuse:
        shutil.rmtree(work)
    shared, long, short = build("public")
    end_anon = build("anonymous")[0]["end"]
    end_anon.key = "end_anonymous"
    shared["end"].key = "end_public"
    cues = narrate(shared, a.narration.resolve()) if a.narration else {}
    keys = a.only.split(",") if a.only else list(dict.fromkeys(long + short))
    segs = {k: segment(shared[k], work, a.chrome) for k in keys}
    if a.only and not a.reuse:
        return
    for k in dict.fromkeys(long + short):
        segs.setdefault(k, work / "seg" / f"{shared[k].key}.mp4")
    segs["end_anonymous"] = segment(end_anon, work, a.chrome) if not a.reuse else work / "seg/end_anonymous.mp4"
    for cut, order in (("long", long), ("short", short)):
        for kind in ("public", "anonymous"):
            out = a.out / f"manyworlds_{cut}_{kind}.mp4"
            silent = out.with_suffix(".silent.mp4") if cues else out
            concat([segs[k] if k != "end" else segs["end" if kind == "public" else "end_anonymous"] for k in order], silent)
            if cues:
                t, voice = 0.0, []
                for k in order:
                    voice += [(t + c, w) for c, w in cues.get(k, [])]
                    t += shared[k].dur
                bed = work / f"music_{cut}.wav"
                if not bed.exists():
                    promo_audio.music(t + 0.5, bed)
                promo_audio.mix(silent, voice, out, bed)
                silent.unlink()
            dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
                                 capture_output=True, text=True).stdout.strip()
            print(f"{out.name}: {float(dur):.1f} s, {out.stat().st_size / 1e6:.1f} MB")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "2.5", "-i", str(a.out / "manyworlds_long_public.mp4"),
                    "-frames:v", "1", str(a.out / "manyworlds_promo_poster.png")], check=True)


if __name__ == "__main__":
    main()
