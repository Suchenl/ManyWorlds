#!/usr/bin/env python
"""Todo-07 policy pilot orchestration on the released AnchorDream robomimic recipe.

  configs       write matched train configs for every condition from the base config
  eval-configs  one eval config per (trained condition, task): rollout on, 50 episodes,
                num_epochs 0, fixed final checkpoint; only that task's human row is evaluated
  collect       parse rollout logs into eval_per_episode-style summaries + CIs

Conditions share tasks, camera, source demos, synthetic subset, architecture,
optimizer, steps, batch size, checkpoint rule and seeds; they differ only in the
synthetic rows (none / AnchorDream rgb suffix / ours rgb suffix / MimicGen obs).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TASKS = ("PnPCounterToSink", "PnPCounterToCab", "OpenSingleDoor")
CONDITIONS = {
    "source_only": ["--source-only"],
    "anchordream": ["--synthetic-rgb-suffix", "_generated_vanilla_189"],
    "ours": ["--synthetic-rgb-suffix", "_generated_action_preserving"],
    "mimicgen_oracle": ["--synthetic-rgb-suffix", ""],
}


def cmd_configs(a) -> None:
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    remap = [x for t in TASKS for x in ("--synthetic-hdf5", f"{t}={Path(a.injected_dir) / t / a.hdf5_name}")]
    for seed in a.seed:
        for cond, extra in CONDITIONS.items():
            name = f"{cond}_seed{seed}"
            argv = [
                sys.executable, str(REPO / "scripts/patch_anchordream_policy_config.py"),
                "--base-config", a.base_config, "--out", str(out / f"{name}.json"), "--name", name,
                *[x for t in TASKS for x in ("--task", t)], *extra,
                "--num-epochs", str(a.num_epochs), "--epoch-every-n-steps", str(a.steps_per_epoch),
                "--batch-size", str(a.batch_size),
                "--save-epochs", str(a.num_epochs), "--no-rollout", "--seed", str(seed),
                "--output-dir", str(Path(a.train_root) / name),
            ]
            if cond != "source_only":
                argv += [*remap, "--synthetic-filter-key", a.filter_key]
            subprocess.run(argv, check=True)


def cmd_eval_configs(a) -> None:
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for cfg_path in sorted(Path(a.train_configs).glob("*_seed*.json")):
        if cfg_path.name.endswith(".provenance.json"):
            continue
        cfg = json.loads(cfg_path.read_text())
        name = cfg["experiment"]["name"]
        # robomimic writes <output_dir>/<name>/<timestamp>/models/
        ckpts = sorted(Path(a.train_root, name).glob(f"**/models/model_epoch_{a.epoch}.pth"))
        if not ckpts:
            print(json.dumps({"skip": name, "reason": "no checkpoint"}))
            continue
        for task in TASKS:
            ev = json.loads(json.dumps(cfg))
            rows = [r for r in ev["train"]["data"] if f"/{task}/" in r["path"] and "/mg/" not in r["path"]
                    and "rgb_suffix" not in r]
            for r in ev["train"]["data"]:
                r["do_eval"] = False
            for r in rows:
                r["do_eval"] = True
            ev["experiment"]["name"] = f"eval_{name}_{task}"
            ev["experiment"]["ckpt_path"] = str(ckpts[-1])
            ev["experiment"]["rollout"].update(enabled=True, n=a.episodes, warmstart=-1, rate=1)
            ev["experiment"]["render_video"] = False
            ev["train"]["num_epochs"] = 0
            ev["train"]["num_data_workers"] = 2
            ev["train"]["output_dir"] = str(Path(a.eval_root) / f"{name}_{task}")
            (out / f"{name}__{task}.json").write_text(json.dumps(ev, indent=2) + "\n")


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def cmd_collect(a) -> None:
    res: dict = {}
    for log in sorted(Path(a.eval_root).glob("*/*/*/logs/log.txt")):
        text = log.read_text(errors="replace")
        # <eval_root>/<run>/eval_<cond>_seed<k>_<task>/<timestamp>/logs/log.txt
        m = re.fullmatch(r"eval_(.+?)_seed(\d+)_(\w+)", log.parents[2].name)
        if not m:
            continue
        cond, seed, task = m.group(1), int(m.group(2)), m.group(3)
        sr = re.findall(r'"Success_Rate":\s*([0-9.]+)', text)
        ne = re.findall(r'"Num_Episode":\s*([0-9.]+)', text)
        if not sr:
            continue
        # A log can hold several complete evaluations of the same checkpoint when duplicate
        # launches share one output directory; the first is the pre-registered one.
        n = int(float(ne[0])) if ne else a.episodes
        k = round(float(sr[0]) * n)
        res.setdefault(cond, {}).setdefault(task, []).append(
            {"seed": seed, "successes": k, "episodes": n, "all_success_rates": [float(s) for s in sr]})
    summary, fill = {}, {}
    for cond in CONDITIONS:
        per_task = {}
        K = N = 0
        for task in TASKS:
            runs = res.get(cond, {}).get(task, [])
            k = sum(r["successes"] for r in runs)
            n = sum(r["episodes"] for r in runs)
            K, N = K + k, N + n
            per_task[task] = {"success": k / n if n else None, "ci95": wilson(k, n), "episodes": n, "runs": runs}
            fill[f"downstream.{cond}.{task}.success"] = per_task[task]["success"]
        mean = [v["success"] for v in per_task.values() if v["success"] is not None]
        summary[cond] = {
            "per_task": per_task,
            "mean_success": sum(mean) / len(mean) if len(mean) == len(TASKS) else None,
            "pooled_ci95": wilson(K, N),
        }
        fill[f"downstream.{cond}.mean_success"] = summary[cond]["mean_success"]
    fill["downstream.unirobo.mean_success"] = fill.get("downstream.ours.mean_success")
    out = Path(a.out_dir)
    (out / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "paper_fill_values.json").write_text(json.dumps(fill, indent=2) + "\n")
    print(json.dumps({c: s["mean_success"] for c, s in summary.items()}))


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs")
    c.add_argument("--base-config", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--train-root", required=True)
    c.add_argument("--injected-dir", required=True)
    c.add_argument("--hdf5-name", default="demo_gentex_im128_randcams_im128.hdf5")
    c.add_argument("--filter-key", required=True)
    c.add_argument("--num-epochs", type=int, required=True)
    c.add_argument("--steps-per-epoch", type=int, default=500)
    c.add_argument("--batch-size", type=int, default=16)
    c.add_argument("--seed", type=int, action="append", required=True)
    e = sub.add_parser("eval-configs")
    e.add_argument("--train-configs", required=True)
    e.add_argument("--train-root", required=True)
    e.add_argument("--eval-root", required=True)
    e.add_argument("--out-dir", required=True)
    e.add_argument("--epoch", type=int, required=True)
    e.add_argument("--episodes", type=int, default=50)
    k = sub.add_parser("collect")
    k.add_argument("--eval-root", required=True)
    k.add_argument("--out-dir", required=True)
    k.add_argument("--episodes", type=int, default=50)
    a = p.parse_args()
    {"configs": cmd_configs, "eval-configs": cmd_eval_configs, "collect": cmd_collect}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
