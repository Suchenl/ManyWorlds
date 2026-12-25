#!/usr/bin/env python3
"""RoboTwin-format arm directory -> Diffusion Policy zarr, identical to policy/DP/process_data.py (head camera
only, state = joint vector t, action = joint vector t+1, last frame dropped) but over every episode of the arm and
with absolute paths, so nothing is written inside the RoboTwin checkout.

    python scripts/policy/to_dp_zarr.py --task beat_block_hammer --arm mwv [--arm-dir ...] [--out ...]

Default output <W_POL>/dp_zarr/<task>-<arm>-50.zarr: the stem becomes the checkpoint dir
<run_dir>/checkpoints/<task>-<arm>-50-<seed>/<epoch>.ckpt (RobotWorkspace naming). Needs zarr (mw-robotwin-dp env).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mw_policy_common as C  # noqa: E402


def main() -> int:
    import cv2
    import h5py
    import zarr

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--arm-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    arm_dir = Path(args.arm_dir or C.W_POL / "arms" / args.task / args.arm)
    out = Path(args.out or C.W_POL / "dp_zarr" / f"{args.task}-{args.arm}-{C.N_DEMOS}.zarr")
    if out.exists():
        raise SystemExit(f"{out} exists; pass a new --out")
    eps = sorted(int(p.stem[len("episode"):]) for p in (arm_dir / "data").glob("episode*.hdf5"))
    if eps != list(range(len(eps))):
        raise SystemExit(f"episode indices in {arm_dir}/data are not contiguous")
    head, state, action, ends, total = [], [], [], [], 0
    for i in eps:
        with h5py.File(arm_dir / "data" / f"episode{i}.hdf5", "r") as f:
            vec = f["joint_action/vector"][()]
            bits = f["observation/head_camera/rgb"][()]
        T = len(vec)
        for j in range(T - 1):
            head.append(cv2.imdecode(np.frombuffer(bits[j], np.uint8), cv2.IMREAD_COLOR))
            state.append(vec[j])
            action.append(vec[j + 1])
        total += T - 1
        ends.append(total)
        print(f"episode {i + 1}/{len(eps)} T={T}", end="\r", flush=True)
    head = np.moveaxis(np.stack(head), -1, 1)   # NHWC -> NCHW
    state, action = np.asarray(state, np.float32), np.asarray(action, np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.group(str(out))
    data, meta = root.create_group("data"), root.create_group("meta")
    comp = zarr.Blosc(cname="zstd", clevel=3, shuffle=1)
    data.create_dataset("head_camera", data=head, chunks=(100, *head.shape[1:]), compressor=comp)
    data.create_dataset("state", data=state, chunks=(100, state.shape[1]), dtype="float32", compressor=comp)
    data.create_dataset("action", data=action, chunks=(100, action.shape[1]), dtype="float32", compressor=comp)
    meta.create_dataset("episode_ends", data=np.asarray(ends), dtype="int64", compressor=comp)
    info = {"task": args.task, "arm": args.arm, "arm_dir": str(arm_dir), "episodes": len(eps), "frames": int(total),
            "head_shape": list(head.shape[1:])}
    (out.parent / f"{out.stem}.info.json").write_text(json.dumps(info, indent=1))
    print(f"\n{json.dumps(info)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
