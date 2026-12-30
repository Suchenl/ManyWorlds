#!/usr/bin/env python
"""Write results.md and eval_per_episode.jsonl for the Todo-07 policy pilot.

Per-episode outcomes are recovered from robomimic's rollout progress lines
(``success=<k>/<n>``, one update per finished episode) in each eval log.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
P = REPO / "_validation_exps/20260924-policy-usefulness"
TASKS = ("PnPCounterToSink", "PnPCounterToCab", "OpenSingleDoor")


def per_episode() -> list[dict]:
    rows = []
    for log in sorted((REPO / "outputs/policy_eval_pilot").glob("*/*/*/logs/log.txt")):
        m = re.fullmatch(r"eval_(.+?)_seed(\d+)_(\w+)", log.parents[2].name)
        text = log.read_text(errors="replace")
        if not m or '"Success_Rate"' not in text:
            continue
        prog = [(float(k), int(n)) for k, n in re.findall(r"success=([0-9.]+)/(\d+)", text)]
        seen, prev = {}, 0.0
        for i, (k, n) in enumerate(prog):
            if i and n < prog[i - 1][1]:
                break  # first complete evaluation only, matching policy_pilot.py collect
            if n not in seen:
                seen[n] = k
        for n in sorted(seen):
            rows.append({"condition": m.group(1), "seed": int(m.group(2)), "task": m.group(3), "episode": n,
                         "success": bool(seen[n] > prev), "log": str(log.relative_to(REPO))})
            prev = seen[n]
    return rows


def main() -> int:
    res = json.loads((P / "results.json").read_text())
    eps = per_episode()
    (P / "eval_per_episode.jsonl").write_text("".join(json.dumps(r) + "\n" for r in eps))
    m = json.loads((P / "dataset/mapping_summary.json").read_text())["accepted_per_task"]
    L = ["# 下游策略小实验（Todo 07）— 结果", "",
         "**结论：地板效应。**在缩短的单视角训练设置下，所有条件在两个抓放任务上成功率均为 0（包括使用仿真原生观测的 MimicGen 上限），开门任务各条件置信区间重叠，未显示任何合成数据相对只用人类数据的收益。该实验在当前设置下不能支持也不能否定 \"policy-useful\"。", "",
         "## 设置", "",
         "- 配方：AnchorDream 发布的 `Jay-Ye/robomimic_dev`（robocasa 分支 bf13ac7）BC-Transformer `mix_50human_300gen`，经 `scripts/policy_pilot.py configs` 修改：单相机 `robot0_agentview_left_image`，仅 3 个试点任务，batch 64，48 epoch × 500 步（24k 步，约为发布配方样本量的 19%），训练中不做 rollout，固定第 48 epoch checkpoint，种子 123/456。",
         "- 评测：每个（条件，种子，任务）50 回合，horizon 500，发布的环境设置（随机相机）；Wilson 95% CI，两个种子合并。",
         f"- 人类数据：每任务 50 条（50_demos），所有条件相同。合成数据：每任务前 100 条 MimicGen 轨迹（预注册交错顺序）用 H3 direct 编辑以 480 px 全长生成，acceptance_v3 通过 {m['OpenSingleDoor']}（OpenSingleDoor）/ {m['PnPCounterToCab']}（PnPCounterToCab）/ {m['PnPCounterToSink']}（PnPCounterToSink）条；AnchorDream（`_generated_vanilla_189`）与 MimicGen 上限（仿真原生观测）使用**完全相同的轨迹和 filter key `matched_100`**，条件之间只有观测来源不同（[dataset_manifest.json](dataset_manifest.json)，`dataset/injection_audit_*.json`）。",
         "- 首轮 256 px 生成不可用，已舍弃（[diagnostics/README.md](diagnostics/README.md)）。", "",
         "## 结果", "", "| 条件 | " + " | ".join(TASKS) + " | 平均 |", "|---|---|---|---|---:|"]
    for cnd, s in res.items():
        cells = []
        for t in TASKS:
            pt = s["per_task"][t]
            k = round((pt["success"] or 0) * pt["episodes"]) if pt["episodes"] else 0
            cells.append("--" if not pt["episodes"] else f"{k}/{pt['episodes']} [{pt['ci95'][0]:.3f}, {pt['ci95'][1]:.3f}]")
        mean = "--" if s["mean_success"] is None else f"{s['mean_success']:.3f}"
        L.append(f"| {cnd} | " + " | ".join(cells) + f" | {mean} |")
    L += ["", "逐回合结果：[eval_per_episode.jsonl](eval_per_episode.jsonl)；训练/评测配置：`train_configs/`、`eval_configs/`；日志：`training_logs/`、`eval_logs/`（robomimic 原始日志在 `outputs/policy_train_pilot/`、`outputs/policy_eval_pilot/`）；论文填充值：[paper_fill_values.json](paper_fill_values.json)。", "",
          "## 执行记录", "",
          "- 4 个 PnPCounterToSink 评测因 nv5000pro 节点重启丢失，从头重跑（`eval_configs/*_rerun.json`，新输出目录）；`policy_pilot.py collect` 的条件解析 bug 已修复后汇总。",
          "- 3 个 mimicgen_oracle 评测（seed456 开门、seed123 水槽、seed456 水槽重跑）因两个启动脚本重复拉起、写入同一输出目录，日志中各有两次完整的 50 回合评测（同一 checkpoint、同一环境种子）。统一只计第一次（预注册的 50 回合）；第二次分别为 0.02、0.00、0.00（第一次为 0.06、0.00、0.00）。旧版汇总误取最后一次，开门曾记为 2/100，现为 4/100；结论不变。",
          "- 若需要可用结论：加长训练（100k–200k 步）或只保留开门任务并增加评测回合。"]
    (P / "results.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"episodes": len(eps)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
