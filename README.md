# One Trajectory, Many Worlds

**Scaling Robot Video-Action Data with Quality-Aware Generative Re-Rendering**

[🌐 Project page](https://suchenl.github.io/ManyWorlds/) · 📄 arXiv (coming soon) · [🤗 Dataset (Hugging Face)](https://huggingface.co/datasets/Suchenl/ManyWorlds-81K) · [🧩 Dataset (ModelScope)](https://modelscope.cn/datasets/suchenl/ManyWorlds-81K) · [🇨🇳 中文说明](README.zh.md)

![ManyWorlds teaser](site/assets/img/teaser.jpg)

A robot demonstration records one behavior in one visual world. Video generators can re-render it in others while
reusing its actions, but a plausible re-rendering may be unusable: it can move the camera, alter the motion, draw
nonexistent robot parts, or leave the edit undone, while every frame looks real. **ManyWorlds** re-renders
demonstrations with a frozen video model and releases a result only if a **Verifier** finds it action compatible with
its source and edit complete.

Verification lowers the human-judged action-incompatible rate from 23.9% to **3.3%**. Using ManyWorlds we build
**ManyWorlds-Dataset-81K**: 80,894 verified video–action pairs from 6,414 demonstrations across 25 embodiments.

## Method

![ManyWorlds pipeline](site/assets/img/pipeline.jpg)

1. **Evidence Extractor** records what the source shows: robot keypoints and masks, the manipulated object, visibility.
2. **Proposer** specifies admissible edits in six families (scene, lighting, material, distractors, robot look, object).
3. **Generator**: a frozen video model renders candidates from the source RGB video and the edit text.
4. **Verifier** compares every candidate with its source (camera, motion, object, robot parts, start state, temporal,
   edit). All applicable checks must pass: missing required scores block release, while unavailable motion or object
   evidence is recorded separately; eligible failures may be retried within budget. To reproduce the frozen release
   rule in `manyworlds.release.gate.evaluate`, pass `rule="v11", require_edit=True` explicitly together with the
   corresponding check scores.

### Does the render move at the right time?

The release rule compares keypoints at corresponding times and checks for optical-flow
artifacts. A smooth motion can still start late. The [timing audit](docs/TIMING.md)
compares motion energy and spatial motion maps over the full clip and in short windows.
Run `python -m manyworlds.verify.timing output_source.mp4 output.mp4 --center -1`
on an H3 input and its render. The flags help prioritize manual review. They leave the
frozen release decisions and recorded action labels unchanged.

If you have the measured source gripper opening, the [gripper timing diagnostic](docs/TIMING.md#when-the-fingers-move-at-the-wrong-time) can also flag early or late finger motion. It has been evaluated on controlled simulator replays.

## A final check: policies trained on the data

As a downstream check, policies trained on verified data from the same candidate pool beat unverified data: 38.3% vs.
29.2% on average over six RoboTwin settings (2D augmentation: 29.8%), and 45.0% vs. 35.6% on a real Franka FR3 under
new lighting, distractors and backgrounds. Full tables are on the [project page](https://suchenl.github.io/ManyWorlds/#policy).

## Repository

```
src/manyworlds/
  dataset_sources/, bench/sources*/   source adapters for 26 simulated and real collections
  production/                         analyze → plan → resolve → compile → generate → verify orchestration
  video_prior/                        generator back-ends (MiniMax-H3 Ref2VA and others)
  engine/, verify/, bench/metrics/    verification checks (camera, keypoints, object, edit, exposure, temporal)
  release/                            release rule and LeRobot v2.1 / HDF5 / TFRecord export
  rendering/, retarget/, multiview/   robot rendering and kinematics helpers
configs/                              production modes, semantic-model endpoints, source and request lists
tests/                                unit tests
scripts/                              public pipeline, scoring, audit, benchmark, policy and simulation scripts
experiments/                          experiment code and reproduction scripts (results stay private)
docs/                                 dataset license notes
site/, site_src/                      project page (GitHub Pages) and its template
tools/                                page, media and promo-video build scripts
```

This release contains the core library, configurations, unit tests, project page, and the public scripts and
experiment code used to build, verify, audit and benchmark the dataset. Experiment results and raw experiment
records are not included. The released dataset (**ManyWorlds-81K**,
80,894 accepted pairs across 6,413 distinct sources and 235 tar shards with JSONL/Parquet indices) is hosted on
[Hugging Face](https://huggingface.co/datasets/Suchenl/ManyWorlds-81K) and
[ModelScope](https://modelscope.cn/datasets/suchenl/ManyWorlds-81K). Model weights, source datasets, raw media,
internal cluster logs, rejected candidates and private working notes are not distributed here. See
[scripts/README.md](scripts/README.md) and [experiments/README.md](experiments/README.md) for the public script and
experiment layout; some historical scripts expect cluster tooling and paths supplied through the environment
variables below.

## Installation

```bash
pip install -e ".[verify,test]"
pytest -q
```

Model weights, datasets and third-party code are located through environment variables:

| Variable | Points to |
|---|---|
| `MANYWORLDS_MODELS` | model weights (SAM 2.1, Grounding DINO, Depth Anything V2, CLIP, Qwen, MiniMax-H3, Wan, RIFE, ...) |
| `MANYWORLDS_DATA` | source robot datasets (RoboCasa, RoboTwin 2.0, DROID, AgiBot World, RH20T, OXE, ...) |
| `MANYWORLDS_THIRD_PARTY` | third-party code (RoboTwin assets, V-JEPA 2, LIBERO, baselines) |
| `MANYWORLDS_OUTPUT` | generation and verification outputs |
| `MANYWORLDS_JOINT_SRC` | `src/` of the robot kinematics package used for forward-kinematics rendering |
| `MANYWORLDS_TOOLS`, `MANYWORLDS_HOME`, `MANYWORLDS_CLUSTER_TOOLS` | optional CLI tools and cluster helpers |
| `MANYWORLDS_REPO` | this repository checkout, used by some scripts (for example `export MANYWORLDS_REPO="$(pwd)"`) |

Tests that need the kinematics package or unavailable analysis dependencies are skipped automatically.

## Data licenses

Code is Apache-2.0. Re-rendered videos inherit the terms of their source collections, several of which are
non-commercial (CC BY-NC-SA 4.0); see [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md).

## Citation

```bibtex
@article{manyworlds2026,
  title   = {One Trajectory, Many Worlds: Scaling Robot Video-Action Data
             with Quality-Aware Generative Re-Rendering},
  author  = {Chen, Yuzhuo and Wang, Xinyu and Shi, Huafeng and Hong, Haoqin and Tu, Jiahang and Wang, Yucheng and Li, Shujuan and Song, Zhiyuan and Xi, Teng and Zhang, Guoxin and Ma, Zehua and Zhang, Weiming},
  journal = {arXiv preprint},
  year    = {2026}
}
```
