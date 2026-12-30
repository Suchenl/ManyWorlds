#!/usr/bin/env python3
"""Run the production gate-v8 motion queue / VLM-rescue CLIs on the policy workspace: their manifest sets
(motion_v8_queue.SETS) name prod files, so this wrapper swaps in the policy manifests before the CLI runs.

    PYTHONPATH=src <F3GS python> scripts/policy/policy_motion.py queue build  --root <W_POL>
    PYTHONPATH=src <F3GS python> scripts/policy/policy_motion.py queue status --root <W_POL>
    PYTHONPATH=src <F3GS python> scripts/policy/policy_motion.py vlm list|run|status --root <W_POL> [--urls ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

DS = Path(__file__).resolve().parents[1] / "dataset"
sys.path.insert(0, str(DS))
sys.path.insert(0, str(DS.parents[1] / "src"))

import motion_v8_queue as Q  # noqa: E402

# name: (manifest relative to <W_POL>, runs, fixed tier); a missing manifest (no retry round yet) contributes nothing
POLICY_SETS = {
    "r0": ("manifest.jsonl", ["h3_sv_turbo"], 2),
    "s1": ("retry_s1.jsonl", ["h3_sv_turbo_s1"], 2),
    "s2": ("retry_s2.jsonl", ["h3_sv_turbo_s2"], 2),
}


def main() -> int:
    tool, argv = sys.argv[1], sys.argv[2:]
    root = Path(argv[argv.index("--root") + 1])
    Q.SETS = {k: v for k, v in POLICY_SETS.items() if (root / v[0]).exists()}
    sys.argv = [tool] + argv
    if tool == "queue":
        return Q.main()
    if tool == "vlm":
        import motion_vlm_rescue as V
        V.SETS = Q.SETS
        return V.main()
    raise SystemExit(f"unknown tool {tool}")


if __name__ == "__main__":
    raise SystemExit(main())
