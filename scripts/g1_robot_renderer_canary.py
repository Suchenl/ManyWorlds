#!/usr/bin/env python
"""G1 canary: production RoboTwin robot through nvdiffrast, then G0-style q recovery.

Image-space RGB+alpha loss only. No L_q / L_FK. Does not train a video model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parent / "UniRobo-joint" / "src"))

from manyworlds.rendering import DifferentiableRobotRenderer  # noqa: E402
from manyworlds.rendering.production_fk import ProductionRobotFK  # noqa: E402
from manyworlds.rendering.production_mesh import load_packed_mesh  # noqa: E402
from manyworlds.rendering.robotwin_camera import as_torch_camera  # noqa: E402


def _git_head() -> str:
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def wrap_angle(x: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(x), torch.cos(x))


def action_rmse(q: torch.Tensor, q_target: torch.Tensor, angular_mask: torch.Tensor) -> torch.Tensor:
    delta = q - q_target
    delta = torch.where(angular_mask, wrap_angle(delta), delta)
    return delta.square().mean().sqrt()


def image_loss(pred, target):
    rgb = F.smooth_l1_loss(pred.rgb, target.rgb)
    alpha = F.smooth_l1_loss(pred.alpha, target.alpha)
    return rgb + 0.25 * alpha, {"rgb": float(rgb.detach()), "alpha": float(alpha.detach())}


def save_png(path: Path, image: torch.Tensor) -> None:
    from PIL import Image
    arr = image.detach().clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
    if arr.ndim == 2:
        Image.fromarray(arr, mode="L").save(path)
    else:
        Image.fromarray(arr).save(path)


def uint8_to_float(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb.astype(np.float32) / 255.0)


def project_points(X_w: torch.Tensor, K: torch.Tensor, T_C_W: torch.Tensor) -> torch.Tensor:
    ones = torch.ones((*X_w.shape[:-1], 1), device=X_w.device, dtype=X_w.dtype)
    Xh = torch.cat([X_w, ones], dim=-1)
    Xc = (T_C_W @ Xh.unsqueeze(-1)).squeeze(-1)[..., :3]
    uv = (K @ Xc.unsqueeze(-1)).squeeze(-1)
    z = uv[..., 2:3].clamp_min(1e-6)
    return uv[..., :2] / z


def draw_markers(rgb: np.ndarray, uvs, colors, radius: int = 3) -> np.ndarray:
    out = rgb.copy()
    h, w = out.shape[:2]
    for (u, v), color in zip(uvs, colors):
        x, y = int(round(float(u))), int(round(float(v)))
        if not (0 <= x < w and 0 <= y < h):
            continue
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        x0, x1 = max(0, x - radius), min(w, x + radius + 1)
        out[y0:y1, x0:x1] = color
    return out


def overlay_rgba(sim_rgb: np.ndarray, render_rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = np.clip(alpha[..., None], 0.0, 1.0)
    return np.clip((1.0 - a) * sim_rgb + a * render_rgb, 0.0, 1.0)


def finite_difference_selected(renderer, fk, mesh, K, T_C_W, q, target, indices, epsilon):
    grads = []
    with torch.no_grad():
        for j in indices:
            qp = q.detach().clone()
            qm = q.detach().clone()
            qp[0, j] += epsilon
            qm[0, j] -= epsilon
            lp, _ = image_loss(renderer.render(fk.link_T_W(qp), mesh, K, T_C_W, require_in_front=False), target)
            lm, _ = image_loss(renderer.render(fk.link_T_W(qm), mesh, K, T_C_W, require_in_front=False), target)
            grads.append((lp - lm) / (2.0 * epsilon))
    return torch.stack(grads)


def recover_one(renderer, fk, mesh, K, T_C_W, q_target, q_init, angular_mask, *, steps, lr, log_every, freeze_mask=None):
    with torch.no_grad():
        target = renderer.render(fk.link_T_W(q_target), mesh, K, T_C_W, require_in_front=False)
        init_render = renderer.render(fk.link_T_W(q_init), mesh, K, T_C_W, require_in_front=False)
        init_loss, _ = image_loss(init_render, target)
        init_rmse = action_rmse(q_init, q_target, angular_mask)
    q_probe = q_init.detach().clone().requires_grad_(True)
    probe = renderer.render(fk.link_T_W(q_probe), mesh, K, T_C_W, require_in_front=False)
    probe_loss, _ = image_loss(probe, target)
    probe_grad = torch.autograd.grad(probe_loss, q_probe)[0]
    q = torch.nn.Parameter(q_init.detach().clone())
    opt = torch.optim.Adam([q], lr=lr)
    history = []
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        pred = renderer.render(fk.link_T_W(q), mesh, K, T_C_W, require_in_front=False)
        loss, parts = image_loss(pred, target)
        if step < steps:
            loss.backward()
            if not torch.isfinite(q.grad).all():
                raise RuntimeError(f"non-finite q gradient at step {step}")
            if freeze_mask is not None:
                q.grad = q.grad * (~freeze_mask).to(q.grad.dtype)
            opt.step()
        if step % log_every == 0 or step == steps:
            history.append({
                "step": step,
                "loss": float(loss.detach()),
                "rgb": parts["rgb"],
                "alpha": parts["alpha"],
                "q_rmse": float(action_rmse(q.detach(), q_target, angular_mask)),
            })
    with torch.no_grad():
        final = renderer.render(fk.link_T_W(q), mesh, K, T_C_W, require_in_front=False)
        final_loss, _ = image_loss(final, target)
        final_rmse = action_rmse(q.detach(), q_target, angular_mask)
        ee_err = (fk.ee_positions(q.detach()) - fk.ee_positions(q_target)).square().mean().sqrt()
    return {
        "initial_loss": float(init_loss),
        "final_loss": float(final_loss),
        "loss_ratio": float(final_loss / init_loss.clamp_min(1e-12)),
        "initial_q_rmse": float(init_rmse),
        "final_q_rmse": float(final_rmse),
        "q_error_ratio": float(final_rmse / init_rmse.clamp_min(1e-12)),
        "probe_grad_norm": float(probe_grad.norm()),
        "final_ee_rmse_m": float(ee_err),
        "q_init": q_init.detach().cpu().flatten().tolist(),
        "q_final": q.detach().cpu().flatten().tolist(),
        "history": history,
        "probe_grad": probe_grad.detach().cpu().flatten().tolist(),
        "target": target,
        "init_render": init_render,
        "final": final,
        "probe_grad_t": probe_grad.detach(),
    }


def write_mp4_or_frames(out_dir: Path, frames: list[np.ndarray], fps: int = 8) -> str:
    frame_dir = out_dir / "sample_rgba_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    for i, fr in enumerate(frames):
        Image.fromarray((np.clip(fr, 0, 1) * 255).round().astype(np.uint8)).save(
            frame_dir / f"frame_{i:04d}.png"
        )
    mp4 = out_dir / "sample_rgba.mp4"
    try:
        import imageio.v2 as imageio
        imageio.mimsave(
            mp4,
            [(np.clip(fr, 0, 1) * 255).round().astype(np.uint8) for fr in frames],
            fps=fps,
        )
        return str(mp4)
    except Exception as exc:  # noqa: BLE001
        print(f"[g1] mp4 write failed ({exc}); kept PNG sequence")
        return str(frame_dir)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="outputs/g1_robot_renderer")
    p.add_argument("--frame", type=int, default=90)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--n-perturb", type=int, default=3)
    p.add_argument("--perturb-rad", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fd-eps", type=float, default=2e-3)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--video-frames", type=int, default=16)
    args = p.parse_args()

    out = Path(args.out)
    cache = out / "_cache"
    if not (cache / "packed_mesh.npz").exists() or not (cache / "episode.npz").exists():
        raise FileNotFoundError(f"missing dump cache under {cache}; run g1_dump_robot_assets.py first")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    ep = np.load(cache / "episode.npz", allow_pickle=False)
    mesh, link_names = load_packed_mesh(cache / "packed_mesh_arm.npz" if (cache / "packed_mesh_arm.npz").exists() else cache / "packed_mesh.npz")
    mesh = mesh.to(device)
    embodiment_dir = str(ep["embodiment"])
    fk = ProductionRobotFK(embodiment_dir, link_names, device=device, dtype=torch.float32)
    q_all = torch.as_tensor(ep["qpos"], device=device, dtype=torch.float32)
    T_idx = int(np.clip(args.frame, 0, q_all.shape[0] - 1))
    q_target = q_all[T_idx:T_idx + 1]
    K_np = np.asarray(ep["K"][T_idx], dtype=np.float64)
    T_np = np.asarray(ep["T_C_W"][T_idx], dtype=np.float64)
    rgb_sim = np.asarray(ep["rgb"][T_idx], dtype=np.uint8)
    H, W = int(rgb_sim.shape[0]), int(rgb_sim.shape[1])
    K, T_C_W = as_torch_camera(K_np, T_np, device=device)
    renderer = DifferentiableRobotRenderer(
        height=H, width=W, near=0.1, far=20.0, antialias=True, background_rgb=(0.0, 0.0, 0.0),
    )

    overlays = out / "overlays"
    overlays.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        ours = renderer.render(fk.link_T_W(q_target), mesh, K, T_C_W, require_in_front=False)
        ee = fk.ee_positions(q_target)[0]
        uv = project_points(ee, K, T_C_W).cpu().numpy()
        left_ep = np.asarray(ep["endpose_left"][T_idx, :3], dtype=np.float64) if ep["endpose_left"].shape[0] else None
        right_ep = np.asarray(ep["endpose_right"][T_idx, :3], dtype=np.float64) if ep["endpose_right"].shape[0] else None
        recorded = []
        if left_ep is not None:
            recorded.append(left_ep)
        if right_ep is not None:
            recorded.append(right_ep)
        rec_t = torch.as_tensor(np.stack(recorded), device=device, dtype=torch.float32) if recorded else None
        rec_uv = project_points(rec_t, K, T_C_W).cpu().numpy() if rec_t is not None else np.zeros((0, 2))
        if rec_t is not None and rec_t.shape == ee.shape:
            ee_err_m = float((ee - rec_t).square().mean().sqrt().detach().cpu())
        else:
            ee_err_m = None
    sim_f = rgb_sim.astype(np.float32) / 255.0
    ours_rgb = ours.rgb[0].detach().cpu().numpy()
    ours_a = ours.alpha[0, ..., 0].detach().cpu().numpy()
    save_png(overlays / "sim_rgb.png", uint8_to_float(rgb_sim).to(device))
    save_png(overlays / "render_rgb.png", ours.rgb[0])
    save_png(overlays / "render_alpha.png", ours.alpha[0].expand(-1, -1, 3))
    overlay = overlay_rgba(sim_f, ours_rgb, ours_a)
    marked = draw_markers(
        overlay,
        list(uv) + list(rec_uv),
        [(0, 1, 0)] * len(uv) + [(1, 0, 0)] * len(rec_uv),
    )
    from PIL import Image
    Image.fromarray((np.clip(marked, 0, 1) * 255).round().astype(np.uint8)).save(overlays / "sim_render_ee_overlay.png")
    Image.fromarray((np.clip(np.concatenate([sim_f, ours_rgb, overlay], axis=1), 0, 1) * 255).round().astype(np.uint8)).save(
        overlays / "sim_vs_render_strip.png"
    )

    depth = ours.depth[0, ..., 0].detach().cpu()
    depth_vis = depth / depth.amax().clamp_min(1e-6)
    save_png(overlays / "render_depth.png", depth_vis.unsqueeze(-1).expand(-1, -1, 3))
    xyz = ours.world_xyz[0].detach().cpu()
    xyz_vis = (xyz - xyz.amin()) / (xyz.amax() - xyz.amin()).clamp_min(1e-6)
    save_png(overlays / "render_xyz.png", xyz_vis)

    angular = torch.as_tensor(fk.spec.angular_mask[fk.spec.actuated_mask], device=device, dtype=torch.bool)
    actuated_names = [d.name for d, m in zip(fk.spec.dofs, fk.spec.actuated_mask) if m]
    gripper_mask = torch.tensor(
        [bool(d.is_gripper) for d, m in zip(fk.spec.dofs, fk.spec.actuated_mask) if m],
        device=device, dtype=torch.bool,
    )
    freeze_mask = gripper_mask
    fd_idx = [i for i, n in enumerate(actuated_names) if n in {"fl_joint1", "fl_joint2", "fl_joint3"}]
    if len(fd_idx) < 3:
        fd_idx = list(range(min(3, q_target.shape[-1])))

    recovery_dir = out / "recovery_runs"
    recovery_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    fd_cos = None
    for p_i in range(args.n_perturb):
        noise = torch.zeros_like(q_target)
        g = torch.Generator(device="cpu")
        g.manual_seed(args.seed + 17 * (p_i + 1))
        n = torch.randn(q_target.shape, generator=g) * args.perturb_rad
        n = n.to(device)
        n = torch.where(angular & (~gripper_mask), n, torch.zeros_like(n))
        q_init = q_target + n
        rec = recover_one(
            renderer, fk, mesh, K, T_C_W, q_target, q_init, angular,
            steps=args.steps, lr=args.lr, log_every=args.log_every, freeze_mask=freeze_mask,
        )
        if p_i == 0:
            fd = finite_difference_selected(
                renderer, fk, mesh, K, T_C_W, q_init, rec["target"], fd_idx, args.fd_eps,
            )
            ag = rec["probe_grad_t"][0, fd_idx]
            fd_cos = float(F.cosine_similarity(ag.flatten(), fd.flatten(), dim=0))
            rec["fd_direction_cosine"] = fd_cos
            rec["fd_joint_names"] = [actuated_names[i] for i in fd_idx]
            rec["fd_autograd"] = ag.detach().cpu().tolist()
            rec["fd_values"] = fd.detach().cpu().tolist()
            save_png(recovery_dir / "run0_target.png", rec["target"].rgb[0])
            save_png(recovery_dir / "run0_initial.png", rec["init_render"].rgb[0])
            save_png(recovery_dir / "run0_final.png", rec["final"].rgb[0])
            save_png(recovery_dir / "run0_target_alpha.png", rec["target"].alpha[0].expand(-1, -1, 3))
            save_png(recovery_dir / "run0_final_alpha.png", rec["final"].alpha[0].expand(-1, -1, 3))
        slim = {k: v for k, v in rec.items() if k not in {"target", "init_render", "final", "probe_grad_t"}}
        (recovery_dir / f"run{p_i}.json").write_text(json.dumps(slim, indent=2))
        runs.append(slim)
        print(json.dumps({"perturb": p_i, "loss_ratio": slim["loss_ratio"], "q_error_ratio": slim["q_error_ratio"]}))

    sample_alpha = out / "sample_alpha"
    sample_alpha.mkdir(parents=True, exist_ok=True)
    n_vid = min(int(args.video_frames), int(q_all.shape[0]))
    vid_idx = np.linspace(0, q_all.shape[0] - 1, n_vid).round().astype(int)
    rgba_frames = []
    with torch.no_grad():
        for i, fi in enumerate(vid_idx):
            Ki, Ti = as_torch_camera(ep["K"][int(fi)], ep["T_C_W"][int(fi)], device=device)
            rend = renderer.render(
                fk.link_T_W(q_all[int(fi):int(fi) + 1]), mesh, Ki, Ti, require_in_front=False,
            )
            rgb = rend.rgb[0].detach().cpu().numpy()
            a = rend.alpha[0, ..., 0].detach().cpu().numpy()
            rgba_frames.append(rgb)
            from PIL import Image as _Image
            rgba = np.concatenate([
                (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8),
                (np.clip(a, 0, 1) * 255).round().astype(np.uint8)[..., None],
            ], axis=-1)
            _Image.fromarray(rgba, mode="RGBA").save(sample_alpha / f"rgba_{i:04d}.png")
            save_png(sample_alpha / f"alpha_{i:04d}.png", rend.alpha[0].expand(-1, -1, 3))
    video_path = write_mp4_or_frames(out, rgba_frames)

    mean_loss_ratio = float(np.mean([r["loss_ratio"] for r in runs]))
    mean_q_ratio = float(np.mean([r["q_error_ratio"] for r in runs]))
    min_grad = float(min(r["probe_grad_norm"] for r in runs))
    passed = mean_loss_ratio < 0.35 and mean_q_ratio < 0.65 and min_grad > 1e-8
    summary = {
        "gate": "G1",
        "result": "PASS" if passed else "FAIL",
        "embodiment": fk.spec.name,
        "commit": _git_head(),
        "device": str(device),
        "frame_index": T_idx,
        "image_hw": [H, W],
        "n_visual_links": len(link_names),
        "n_vertices": int(mesh.vertices_local.shape[0]),
        "n_faces": int(mesh.faces.shape[0]),
        "fk": "imported TorchFKNative + visual-link chains reusing native Rodrigues",
        "loss": "RGB + 0.25 * alpha; no L_q / L_FK",
        "camera_source": "hdf5 observation/head_camera intrinsic_cv + extrinsic_cv",
        "ee_fk_vs_recorded_rmse_m": ee_err_m,
        "fd_direction_cosine": fd_cos,
        "fd_joints": [actuated_names[i] for i in fd_idx],
        "mean_loss_ratio": mean_loss_ratio,
        "mean_q_error_ratio": mean_q_ratio,
        "min_probe_grad_norm": min_grad,
        "perturbations": [
            {
                "loss_ratio": r["loss_ratio"],
                "q_error_ratio": r["q_error_ratio"],
                "initial_q_rmse": r["initial_q_rmse"],
                "final_q_rmse": r["final_q_rmse"],
                "probe_grad_norm": r["probe_grad_norm"],
            }
            for r in runs
        ],
        "gates": {
            "mean_loss_ratio<0.35": mean_loss_ratio < 0.35,
            "mean_q_error_ratio<0.65": mean_q_ratio < 0.65,
            "min_probe_grad_norm>1e-8": min_grad > 1e-8,
        },
        "artifacts": {
            "overlays": str(overlays),
            "recovery_runs": str(recovery_dir),
            "sample_rgba": video_path,
            "sample_alpha": str(sample_alpha),
            "camera_report": str(out / "camera_report.json"),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps({k: summary[k] for k in ("result", "mean_loss_ratio", "mean_q_error_ratio", "fd_direction_cosine", "ee_fk_vs_recorded_rmse_m")}, indent=2))
    print("G1", summary["result"])
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
