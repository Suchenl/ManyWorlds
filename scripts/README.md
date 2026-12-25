# Scripts

Operational scripts used to build, verify, audit and benchmark ManyWorlds data and to train and evaluate
downstream policies in simulation. They are thin entry points over the core library in
`src/manyworlds/`. Model weights, source datasets, third-party repositories and GPU/cluster infrastructure are not
included; several scripts were written for a Linux GPU cluster and need path or launcher adaptation for a new
machine.

## Environment

Paths that belonged to the original machines were replaced with environment-variable placeholders. Set the ones
your workflow needs:

| Variable | Points to |
|---|---|
| `MANYWORLDS_REPO` | this repository checkout (for example `export MANYWORLDS_REPO="$(pwd)"`) |
| `MANYWORLDS_MODELS` | model weights (SAM 2.1, Grounding DINO, Depth Anything V2, CLIP, Qwen, MiniMax-H3, Wan, RIFE, ...) |
| `MANYWORLDS_DATA` | source robot datasets (RoboCasa, RoboTwin 2.0, DROID, AgiBot World, RH20T, OXE, ...) |
| `MANYWORLDS_THIRD_PARTY` | third-party code and assets (RoboTwin, ManiSkill, openpi, FastWAM, baselines, ...) |
| `MANYWORLDS_OUTPUT` | generation, verification and training outputs |
| `MANYWORLDS_HOME` | optional shared workspace root containing `MODELS/`, `miniconda3/` and helper repos |
| `MANYWORLDS_TOOLS`, `MANYWORLDS_CLUSTER_TOOLS` | optional tool environments and cluster helpers (`nodes.tsv`, launchers) |
| `MANYWORLDS_JOINT_SRC` | `src/` of the robot kinematics package used for forward-kinematics rendering |

Some scripts also read model-server URLs from their command line or environment (for example `H3_SERVER_URL`,
`UBENCH_VLM_URL`, `UNIROBO_PLANNER_URL`). Addresses that were private were replaced by `127.0.0.1`,
`gpu-cluster` or `proxy.example`; replace them with your own endpoints.

## Layout

- **Production orchestration and generation**
  - `run_production_mode.py` — unified production-mode runner over a JSON manifest; always materializes the
    semantic plan and compiled prompt before optional generation (`--dry-run` stops before inference).
  - `h3_ref2va_server.py`, `h3_ref2va_client.py`, `h3_serve.sh`, `h3_fleet_up.sh`, `h3_full_job_queue.sh`,
    `bench_serve_model.sh` — resident MiniMax-H3 Ref2VA / benchmark generator servers.
  - `serve_semantic_*.sh`, `vlm_semantic_planner_server.py`, `smoke_semantic_providers.py`,
    `planner_canary.py` — semantic planner / VLM judge servers.
  - `kling_motion_control_runner.py`, `run_renderer_canary.sh`, `g1_*`, `g2_*`, `robocasa_*`, `patch_anchordream_*`,
    `register_anchordream_*`, `download_*` — renderer, asset-conversion and generator probes.
- **Dataset construction and release**
  - `dataset_sources.py`, `dataset_generate_turbo.py`, `dataset_verify.py`, `dataset_export_lerobot.py`,
    `dataset_lerobot_to_hdf5.py`, `dataset_launch.sh` — source indexing, turbo generation workers, release-gate
    verification and LeRobot v2.1 / HDF5 export.
  - `scripts/dataset/` — request library construction, request assignment, manifest/release merging, production
    queue workers and round scripts.
  - `scripts/public_release/build_public_release.py`, `run_full.sh`, `repack_domains.sh` — builds the
    tar-sharded public staging copy (metadata, pair tars, source tars, checksums, report and dataset card) from a
    frozen release manifest; it does not upload.
- **Verification, scoring and audit**
  - `bench_score_preservation.py`, `metrics_v9_score.py`, `score_action_preserving_runs.py`,
    `score_multiview_consistency.py`, `build_core_tables.py`, `build_dev_report.py` — preservation / physics /
    VLM scoring and table generation.
  - `scripts/audit/` — human and model audit sampling, labeling server, leak checks, calibration and paper
    number regeneration.
- **Benchmark and action-preserving experiments**
  - `bench_build_requests.py`, `bench_build_sources_*.py`, `bench_generate.py`, `bench_score_preservation.py`,
    `bench_w9_*`, `bench_realism_*`, `scripts/bench/` and `configs/bench/` — UniRobo-Bench source/request
    construction, generation and scoring.
  - `run_action_preserving_experiment.py`, `build_action_preserving_manifest.py`, `score_action_preserving_runs.py`,
    `extract_action_preserving_frames.py`, `analyze_action_preserving_experiment.py`,
    `run_multiview_canary.py`, `calibrate_geometry_metric.py` — matched Direct-Edit vs Visual-Action experiments
    and multi-view canaries.
- **Policies**
  - `policy_train.sh`, `policy_pilot.py`, `policy_pipeline_stage2.sh`, `write_policy_results.py`,
    `prepare_policy_utility_split.py` and `scripts/policy/` — RoboTwin policy data assembly, training,
    evaluation queues, task configs and result aggregation. Real-robot deployment and validation material is not
    part of the public release.

## Typical checks

From the repository root:

```bash
pip install -e ".[verify,test]"
pytest -q

export MANYWORLDS_REPO="$(pwd)"
python scripts/run_production_mode.py --help
python scripts/dataset_export_lerobot.py --help
```

For production-mode examples, see `configs/production_modes/README.md` and
`configs/production_modes/examples/`. Full dataset generation, GPU scoring and policy training require the
matching weights, datasets and third-party packages described in the top-level README.
