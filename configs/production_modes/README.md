# Production-mode manifests

All modes use `scripts/run_production_mode.py`.

Each manifest is JSON and must provide:
- `mode`
- `embodiment_id`
- `source_action` or a source-action identifier understood by the local runner
- `visual_action` path
- `camera`
- optional role-labeled `references`
- optional `measured_aperture_m`
- optional `target_camera`
- optional `transform_spec`

Reference roles are enforced by `src/manyworlds/production/registry.py`; they are not free-form prompt hints.

Canonical H3 ordering:
- Picture 1..N = image references in manifest order
- Video 1 = compiled target-camera Visual Action
- Video 2..N = video references in manifest order

Use the resident planner only when semantic parsing is needed. If all constraints are explicit/numeric, omit `--planner-url` and use the deterministic rule-based planner.

Templates in `examples/` are intentionally path placeholders. Copy one into the experiment directory and replace placeholders rather than editing the canonical templates.
