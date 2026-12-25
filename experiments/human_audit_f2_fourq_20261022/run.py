#!/usr/bin/env python3
"""Recompute the frozen four-question human-audit report.

Assumptions and metrics: use the final A1 labels (100 items), independent A2
labels (the assigned 40-item subset), the fixed weight_j2 strata, and compact
Opus 5.5 / GPT-5.6 categorical judgments. The analyzer reports weighted action
compatibility, start-state leakage, edit completion, overall usability, and
agreement; automatic model judgments are comparisons, never human ground truth.
No media are loaded.

Run from the ManyWorlds repository root:
    python3 experiments/human_audit_f2_fourq_20261022/run.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

EXP = Path(__file__).resolve().parent
PROJECT = EXP.parents[1]
ANALYZER = PROJECT / "scripts/audit/analyze_model_audit.py"
DATA = Path("experiments/human_audit_f2_fourq_20261022/data")

CARD = """# 实验：新测试集 2 四题人工审核与自动评审校准

## 目的与假设

- **目的**：用 100 条主审和其中 40 条独立复核，估计四项人工判断及审核员一致性，并与自动评审结果作口径受限的比较。
- **假设**：本次是按冻结协议进行的描述性校准，不预设模型必须达到某个一致率，也不把自动评审当作人工真值。

## 设置

- **数据**：新测试集 2；A1 审核 100 条，A2 按 v11 通过、起始状态泄漏拒绝、其他拒绝三层复核 40 条。
- **协议**：`f2_fourq_20261022`，4 个必答问题；异常原因仅在条件满足时填写，作为描述性标签。
- **加权与区间**：使用固定 `weight_j2`，按分层抽样设计计算加权估计及区间。
- **自动评审比较**：Opus 5.5、GPT-5.6 和起始状态泄漏检查器输出都是模型判断；与人工答案的比较不是准确率或真值评估。
- **媒体**：本次可复算包不含视频；报告重算只使用冻结答案、抽样字段和模型分类字段。

## 一键复现

从仓库根目录运行：

```bash
python3 experiments/human_audit_f2_fourq_20261022/run.py
```

## 结果

以下为官方分析脚本按归档输入重新生成的完整报告。

---

"""


def main() -> int:
    if not ANALYZER.is_file():
        raise SystemExit(f"找不到统一分析脚本：{ANALYZER}")
    with tempfile.TemporaryDirectory(prefix=".audit-recompute-", dir=EXP) as temp:
        subprocess.run(
            [
                sys.executable, str(ANALYZER),
                "--human-calib-f2", str(DATA / "human_calib_f2"),
                "--fresh2", str(DATA / "fresh2"),
                "--human", "A1", "--human2", "A2", "--final",
                "--out", temp,
            ],
            cwd=PROJECT,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        generated = Path(temp)
        shutil.copyfile(generated / "analysis_A1_A2.json", EXP / "results.json")
        report = (generated / "analysis_A1_A2.md").read_text(encoding="utf-8")
        (EXP / "results.md").write_text((CARD + report).rstrip() + "\n", encoding="utf-8")
    print(f"已更新：{EXP / 'results.md'} 和 {EXP / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
