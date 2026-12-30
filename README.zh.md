# One Trajectory, Many Worlds

**用质量感知的生成式重渲染扩展机器人视频–动作数据**

[🌐 项目主页](https://suchenl.github.io/ManyWorlds/) · [📄 论文（arXiv）](https://arxiv.org/abs/2612.43752) · [PDF](https://arxiv.org/pdf/2612.43752) · [🤗 数据集（Hugging Face）](https://huggingface.co/datasets/Suchenl/ManyWorlds-81K) · [🧩 数据集（ModelScope）](https://modelscope.cn/datasets/suchenl/ManyWorlds-81K) · [🇬🇧 English](README.md)

![ManyWorlds](site/assets/img/teaser.jpg)

一条机器人示教只在一个视觉世界里记录一种行为。视频生成模型可以把它重渲染到别的世界并复用原动作，但看起来真实的重渲染不一定可用：它可能移动相机、改变动作、画出不存在的机器人部件，或者根本没完成要求的编辑，而每一帧看上去都很真实。**ManyWorlds** 用冻结的视频模型重渲染示教，只有当 **Verifier** 判定结果与源视频动作兼容、且编辑已完成时才发布。

验证把人工判定的动作不兼容率从 23.9% 降到 **3.3%**。基于 ManyWorlds，我们构建了 **ManyWorlds-Dataset-81K**：来自 25 种本体、6,414 条示教的 80,894 对已验证视频–动作数据。

## 方法

1. **Evidence Extractor**：记录源视频里能看到什么，包括机器人关键点和掩码、被操作物体及其可见性。
2. **Proposer**：在六类编辑（场景、光照、材质、干扰物、机器人外观、物体）中给出可行的编辑。
3. **Generator**：冻结的视频模型根据源视频和编辑文本渲染候选。
4. **Verifier**：逐项把候选与源视频比较（相机、动作、物体、机器人部件、起始状态、时序、编辑），所有适用项均须通过（必需项缺分即阻断发布，运动或物体证据不可用时单独记录）；符合条件的失败可在预算内换种子重试。调用 `manyworlds.release.gate.evaluate` 复现冻结的发布规则时，需显式传入 `rule="v11", require_edit=True` 与对应评分输入。

### 动作执行的时机是否一致？

发布规则比较对应时刻的关键点，并用光流检查时序伪影。动作看起来平滑，仍可能整体提前或滞后。[时序复核工具](docs/TIMING.md) 比较运动量与空间运动图，同时检查整段偏移和局部变速。对 H3 的实际输入和生成视频运行 `python -m manyworlds.verify.timing output_source.mp4 output.mp4 --center -1`。标记用于筛选需要人工复核的片段，保留原始发布决策和动作标签。

有源视频逐帧实测的夹爪开度时，还可用[夹爪时机复核工具](docs/TIMING.md#when-the-fingers-move-at-the-wrong-time)检查手指动作提前或滞后。该方法目前只在受控仿真回放上验证过。

## 这些数据能让策略学得更好吗？

在 RoboTwin 上，每条示教加入相同数量的视频，筛选组的平均成功率为 38.3%，同池随机选样为 29.2%。在 24 个任务和环境组合中，筛选组有 22 个领先。加入光照与阴影的 2D Aug+ 平均为 32.9%，其中两项任务优于筛选组。真实 Franka FR3 在新光照、干扰物和新背景下的平均成功率由 35.6% 升至 45.0%。示例见[项目主页](https://suchenl.github.io/ManyWorlds/#policy)。

### 离线复算论文结果

在仓库根目录运行 `python3 paper_results/reproduce.py`，可用[汇总计数](paper_results/)复算 RoboTwin 策略对比、任务与环境权重变化的影响，以及人审点估计。只需 Python 3.9 及以上版本，无需 GPU、模型或完整数据集。

## 仓库内容与安装

代码结构、环境变量和测试方法见 [README.md](README.md)。本次发布包含核心库代码、配置、单元测试、项目主页，以及用于构建、验证、审计和评测数据集的公开脚本与实验代码（见 [scripts/README.md](scripts/README.md) 与 [experiments/README.md](experiments/README.md)）。本仓库公开部分汇总计数，逐条实验记录未公开。数据集（**ManyWorlds-81K**，80,894 对已通过样本，覆盖 6,413 个独立源、235 个 tar 分片与 JSONL/Parquet 索引）托管在 [Hugging Face](https://huggingface.co/datasets/Suchenl/ManyWorlds-81K) 与 [ModelScope](https://modelscope.cn/datasets/suchenl/ManyWorlds-81K)。模型权重、源数据集、原始媒体、内部集群日志、被拒候选与私有工作记录不包含在本仓库中；部分历史脚本依赖集群工具和环境变量提供的路径。

```bash
pip install -e ".[verify,test]"
pytest -q
```

## 数据许可

代码采用 Apache-2.0。重渲染视频沿用各源数据集的许可，其中若干为非商用（CC BY-NC-SA 4.0），详见 [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md)。

## 引用

[下载 BibTeX](https://suchenl.github.io/ManyWorlds/manyworlds.bib)

```bibtex
@misc{chen2026trajectoryworldsscalingrobot,
  title         = {One Trajectory, Many Worlds: Scaling Robot Video-Action Data with Quality-Aware Generative Re-Rendering},
  author        = {Yuzhuo Chen and Xinyu Wang and Huafeng Shi and Haoqin Hong and Jiahang Tu and Yucheng Wang and Shujuan Li and Zhiyuan Song and Teng Xi and Guoxin Zhang and Zehua Ma and Weiming Zhang},
  year          = {2026},
  eprint        = {2612.43752},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.43752}
}
```
