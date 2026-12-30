"""Dump RoboTwin episode q/camera/RGB + packed link-local meshes for the G1 canary.

Runs in the RoboTwin python (h5py + trimesh + pycollada). Does not invoke
nvdiffrast. Mesh files are read from ROBOTWIN_ROOT and are not copied into git.
"""
from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JOINT_SRC = ROOT.parent / "UniRobo-joint" / "src"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(JOINT_SRC))

from unirobo.data.hdf5_io import read_episode  # noqa: E402
from manyworlds.rendering.joint_imports import import_embodiment_spec  # noqa: E402
from manyworlds.rendering.production_mesh import (  # noqa: E402
    pack_urdf_visuals,
    save_packed_mesh,
)
from manyworlds.rendering.robotwin_camera import (  # noqa: E402
    extrinsic_cv_to_T_C_W,
    sapien_camera_pose_to_T_C_W,
)

DEFAULT_EMB = (
    os.path.expandvars("${MANYWORLDS_THIRD_PARTY}/benchmark/"
    "RoboTwin/assets/embodiments/aloha-agilex")
)
DEFAULT_H5 = (
    os.path.expandvars("${MANYWORLDS_DATA}/"
    "RoboTwin2.0/unpacked/lift_pot/aloha-agilex_clean_50/data/episode0.hdf5")
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--embodiment", default=DEFAULT_EMB)
    p.add_argument("--hdf5", default=DEFAULT_H5)
    p.add_argument("--camera", default="head_camera")
    p.add_argument("--out", default="outputs/g1_robot_renderer")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "_cache"
    cache.mkdir(parents=True, exist_ok=True)

    EmbodimentSpec, load_embodiment, _ = import_embodiment_spec()
    spec = load_embodiment(args.embodiment)
    mesh, link_names = pack_urdf_visuals(args.embodiment)
    save_packed_mesh(cache / "packed_mesh.npz", mesh, link_names)
    from unirobo.data.robotwin_assets import arm_joint_names
    from unirobo.render.urdf_visuals import arm_subtree_links
    from manyworlds.rendering.production_mesh import urdf_path_from_embodiment
    keep = arm_subtree_links(
        urdf_path_from_embodiment(args.embodiment),
        arm_joint_names(Path(args.embodiment) / "config.yml"),
    )
    arm_mesh, arm_names = pack_urdf_visuals(
        args.embodiment, max_faces_per_geom=0, keep_links=keep,
    )
    save_packed_mesh(cache / "packed_mesh_arm.npz", arm_mesh, arm_names)

    episode = read_episode(args.hdf5, cams=(args.camera,))
    rgb = episode.rgb[args.camera]
    K = np.asarray(episode.K[args.camera], dtype=np.float64)
    T = extrinsic_cv_to_T_C_W(episode.extr[args.camera])
    np.savez_compressed(
        cache / "episode.npz",
        qpos=np.asarray(episode.qpos, dtype=np.float64),
        K=K,
        T_C_W=T,
        rgb=rgb,
        endpose_left=np.asarray(episode.endpose.get("left", np.zeros((0, 7)))),
        endpose_right=np.asarray(episode.endpose.get("right", np.zeros((0, 7)))),
        frame_idx=np.asarray(episode.frame_idx, dtype=np.int32),
        camera=np.asarray(args.camera),
        hdf5=np.asarray(str(args.hdf5)),
        embodiment=np.asarray(str(args.embodiment)),
    )

    cam = next((c for c in spec.static_cameras if c.name == args.camera), None)
    config_T = None
    if cam is not None:
        config_T = sapien_camera_pose_to_T_C_W(cam.position, cam.forward, cam.left)
    hdf5_T0 = T[0]
    report = {
        "embodiment": spec.name,
        "embodiment_dir": str(Path(args.embodiment).resolve()),
        "hdf5": str(Path(args.hdf5).resolve()),
        "camera": args.camera,
        "n_frames": int(episode.qpos.shape[0]),
        "qpos_width": int(episode.qpos.shape[1]),
        "n_actuated": int(spec.n_actuated),
        "n_dof_tokens": int(len(spec.dofs)),
        "image_hw": [int(rgb.shape[1]), int(rgb.shape[2])],
        "K_frame0": K[0].tolist(),
        "T_C_W_hdf5_frame0": hdf5_T0.tolist(),
        "T_C_W_config_yml": None if config_T is None else config_T.tolist(),
        "config_vs_hdf5_T_maxabs": (
            None if config_T is None else float(np.abs(config_T - hdf5_T0).max())
        ),
        "mesh": {
            "n_visual_links": len(link_names),
            "link_names": link_names,
            "n_vertices": int(mesh.vertices_local.shape[0]),
            "n_faces": int(mesh.faces.shape[0]),
            "arm_n_visual_links": len(arm_names),
            "arm_link_names": arm_names,
            "arm_n_vertices": int(arm_mesh.vertices_local.shape[0]),
            "arm_n_faces": int(arm_mesh.faces.shape[0]),
        },
        "dof_names_actuated": [
            d.name for d, m in zip(spec.dofs, spec.actuated_mask) if m
        ],
        "ee_links": list(spec.ee_links),
        "fk_imported": "unirobo.domain.embodiment.fk_torch.TorchFKNative",
        "spec_imported": "unirobo.domain.embodiment.spec.EmbodimentSpec",
    }
    (out / "camera_report.json").write_text(json.dumps(report, indent=2))
    (cache / "dump_meta.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"wrote": str(out), "mesh_faces": report["mesh"]["n_faces"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
