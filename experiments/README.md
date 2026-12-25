# Experiments

Experiment code and reproduction scripts referenced by the ManyWorlds paper. The public copy contains only
scripts (`*.py` / `*.sh`) and the model-path configuration; experiment results, result cards, audit labels,
run logs, raw media and real-robot material are kept in the private working repository and are not included here.

## Contents

| Directory | Code included |
|---|---|
| [`20261021_external_engine_audit/`](20261021_external_engine_audit/) | Reproducibility audit scripts for external robot augmentation engines, QC and RoboRender input/preflight helpers. |
| [`human_audit_f2_fourq_20261022/`](human_audit_f2_fourq_20261022/) | Re-analysis entry point for the four-question human audit. Labels and result records are not included. |
| [`multiview_robot_mask_estimated_real/`](multiview_robot_mask_estimated_real/) | Runner for the estimated-robot-mask multi-view ablation. Results and run logs are not included. |
| [`multiview/`](multiview/) | Evaluation-set builders, geometry checks, generation/eval and scoring scripts for the earlier multi-view consistency experiments. |

Configuration:

- [`model_paths.yaml`](model_paths.yaml) — model directory layout used by the external-engine audit, expressed
  through the `MANYWORLDS_*` environment variables.

## Running code

Use the repository root as the working directory and set the environment variables listed in
[`../scripts/README.md`](../scripts/README.md) and the top-level README. Some runners need local result data
that is intentionally absent from the public release; inspect their `--help` or source before running.
