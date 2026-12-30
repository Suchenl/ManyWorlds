"""Gripper open/closed state read from a video through zoomed crops around the gripper.

The per-frame gripper centre comes from the tracker on a generated video (GT-projected fingertips are
used on source videos only, for validation). Each arm gets a fixed-size square crop (size from the
source's projected finger spread), upsampled, then one of several readers turns it into an
"openness" score (higher = more open) that feeds ``preservation.gripper_from_apertures``:

- ``probe``: logistic probe on frozen DINOv3 crop features, trained on calibration sources only.
- ``sam2``: SAM 2.1 fingertip masks on the crop video; openness = centroid distance / crop size.
- ``locate``: LocateAnything-3B finger boxes on single crops; openness = box-centre distance / crop size.
- ``vlm``: the VLM judge labels batches of crops open / partially closed / closed.

GT closed on the source side is read from finger joint qpos (``closed_from_aperture``), not the
command, so it matches what is visible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..paths import BENCH_OUT

CLOSED_FRACTION = 0.75       # closed <=> aperture < 0.75 * fully-open aperture (grasps stop on the object)
CROP_SCALE = 2.5             # crop side = CROP_SCALE * p90 projected finger spread, clipped below
MIN_CROP_PX_AT_480 = 96
MAX_CROP_FRACTION = 0.5
PASS_BALANCED_ACC = 0.8
FINGER_TOL_M = 0.03          # RoboTwin finger link origins sit ~1-2 cm inside the finger
# fully-open finger aperture (metres), p99 over calibration sources per gripper
OPEN_APERTURE_M = {"panda": 0.08, "aloha": 0.09, "arx": 0.088, "franka": 0.08, "piper": 0.08, "ur5": 0.1046}


@dataclass
class ArmTrack:
    """One gripper in one source video. ``center`` (T, 2) px, ``tips`` (T, 2, 2) px or None,
    ``valid`` (T,) centre in frame, ``size`` crop side px, labels from qpos and command,
    ``tips_visible`` (T,) both fingertips unoccluded in the source render (the state is only
    readable on those frames)."""
    embodiment: str
    column: int
    center: np.ndarray
    tips: np.ndarray | None
    valid: np.ndarray
    size: float
    aperture_m: np.ndarray
    closed: np.ndarray
    closed_cmd: np.ndarray
    tips_visible: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


def closed_from_aperture(aperture_m: np.ndarray, embodiment: str) -> np.ndarray:
    return np.asarray(aperture_m, float) < CLOSED_FRACTION * OPEN_APERTURE_M[embodiment]


def arm_embodiments(source_id: str) -> list[str]:
    """Per-``gripper_closed`` column gripper type from the source id (rc-* Panda; rt-<left>_<right>-*)."""
    if source_id.startswith("rc-"):
        return ["panda"]
    cfg = source_id.split("-")[1]
    return ["aloha", "aloha"] if cfg == "aloha" else cfg.split("_")


def crop_size(tips: np.ndarray, valid: np.ndarray, height: int, width: int) -> float:
    lo = MIN_CROP_PX_AT_480 * height / 480
    hi = MAX_CROP_FRACTION * min(height, width)
    d = np.linalg.norm(tips[:, 0] - tips[:, 1], axis=-1)[valid]
    d = d[np.isfinite(d)]
    s = CROP_SCALE * float(np.percentile(d, 90)) if len(d) else lo
    return float(np.clip(s, lo, hi))


def in_frame_xy(xy: np.ndarray, height: int, width: int) -> np.ndarray:
    return np.isfinite(xy).all(-1) & (xy[..., 0] >= 0) & (xy[..., 0] < width) & (xy[..., 1] >= 0) & (xy[..., 1] < height)


def source_arms(source_dir: Path) -> list[ArmTrack]:
    """GT arm tracks for a source (RoboCasa fingertip keypoints; RoboTwin finger links from the raw
    W4 frames), for validation and calibration only."""
    rec = json.loads((source_dir / "source.json").read_text())
    sid, h, w = rec["source_id"], rec["height"], rec["width"]
    gt = np.load(source_dir / "gt.npz", allow_pickle=True)
    ap = gt["gripper_aperture_m"].reshape(len(gt["gripper_aperture_m"]), -1)
    cmd = gt["gripper_closed"].reshape(len(ap), -1).astype(bool)
    embs = arm_embodiments(sid)
    arms = []
    if sid.startswith("rc-"):
        names = [str(n) for n in gt["keypoint_names"]]
        a, b = names.index("gripper0_right_finger_joint1_tip"), names.index("gripper0_right_finger_joint2_tip")
        tips_all = [np.stack([gt["keypoints"][:, a], gt["keypoints"][:, b]], 1)]
        from .kp_visibility import load_sidecar

        kv = load_sidecar(source_dir)
        tips_vis = [None if kv is None else kv[:, a] & kv[:, b]]
    else:
        from ..sources.common import project

        raw = np.load(rec["extra"]["raw_frames"])
        cam = rec["camera"].replace("_camera", "")
        K, E3 = raw[f"{cam}_K"], raw[f"{cam}_E"]
        from .kp_visibility import depth_visibility

        depth = raw[f"{cam}_depth"]
        T_cw = np.stack([np.vstack([e[:3, :4], [0, 0, 0, 1]]) for e in E3])
        tips_all, tips_vis = [], []
        for side in ("left", "right"):
            f = raw[f"fingers_{side}"]
            tips_all.append(np.stack([project(f[t], K[t], T_cw[t])[0] for t in range(len(f))]))
            tips_vis.append(depth_visibility(f, K, T_cw, depth, (h, w), tol_m=FINGER_TOL_M).all(1))
    for col, tips in enumerate(tips_all):
        center = tips.mean(1)
        valid = in_frame_xy(center, h, w)
        if valid.mean() < 0.3:
            continue
        emb = embs[col]
        arms.append(ArmTrack(emb, col, center.astype(np.float32), tips.astype(np.float32), valid,
                             crop_size(tips, valid, h, w), ap[:, col].astype(np.float32),
                             closed_from_aperture(ap[:, col], emb), cmd[:, col], tips_vis[col]))
    return arms


def crop_frames(frames: np.ndarray, center: np.ndarray, size: float, out: int,
                jitter: tuple[float, float] = (0.0, 0.0), seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(T, out, out, 3) crops centred on ``center`` (zero padding outside the frame) and the (T, 2, 3)
    affine maps image->crop. ``jitter`` = (centre sigma, log-scale sigma) as fractions of the crop."""
    import cv2

    rng = np.random.default_rng(seed)
    crops = np.zeros((len(frames), out, out, 3), np.uint8)
    maps = np.zeros((len(frames), 2, 3), np.float32)
    for t, f in enumerate(frames):
        c = np.nan_to_num(center[t], nan=0.0).astype(np.float64)
        s = size
        if jitter[0] > 0 or jitter[1] > 0:
            c = c + rng.normal(0, jitter[0] * size, 2)
            s = size * float(np.exp(rng.normal(0, jitter[1])))
        k = out / s
        m = np.array([[k, 0, out / 2 - k * c[0]], [0, k, out / 2 - k * c[1]]], np.float32)
        crops[t] = cv2.warpAffine(f, m, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        maps[t] = m
    return crops, maps


def apply_affine(m: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return xy @ m[:, :2].T + m[:, 2]


def balanced_accuracy(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    if mask is not None:
        pred, gt = pred[mask], gt[mask]
    parts = [float((pred[m] == gt[m]).mean()) for m in (gt, ~gt) if m.any()]
    return float(np.mean(parts)) if len(parts) == 2 else None


def relative_closed(openness: np.ndarray) -> np.ndarray:
    """Calibration-free rule for geometric readers: closed <=> openness < CLOSED_FRACTION * p95 over the
    video (assumes the gripper is fully open at some point in the episode). NaN frames are held."""
    o = np.asarray(openness, float).copy()
    ok = np.isfinite(o)
    if not ok.any():
        return np.zeros(len(o), bool)
    idx = np.where(ok, np.arange(len(o)), 0)
    np.maximum.accumulate(idx, out=idx)
    o = o[idx]
    o[: int(np.argmax(ok))] = o[int(np.argmax(ok))]
    return o < CLOSED_FRACTION * np.percentile(o, 95)


def median_smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    from scipy.ndimage import median_filter

    return median_filter(np.asarray(x, float), size=k, mode="nearest")


class DinoFeatures:
    """Frozen DINOv3 ViT-L/16 crop embedding: [CLS, mean patch token] (2 x 1024), plus the patch tokens
    average-pooled to a ``grid`` x ``grid`` layout when ``grid`` > 0 (keeps where the fingers are)."""

    def __init__(self, model_path: str | None = None, device: str = "cuda", grid: int = 0):
        import torch
        from transformers import AutoModel

        if model_path is None:
            from ..paths import resolve

            model_path = str(resolve("metrics", "dinov3_vitl16"))
        self.torch, self.device, self.grid = torch, device, grid
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16).to(device).eval()
        self.n_reg = int(getattr(self.model.config, "num_register_tokens", 0))
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, crops: np.ndarray, batch: int = 256) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(crops), batch):
                x = torch.from_numpy(crops[i:i + batch]).to(self.device).permute(0, 3, 1, 2).float() / 255
                x = ((x - self.mean) / self.std).to(torch.bfloat16)
                hs = self.model(pixel_values=x).last_hidden_state
                patches = hs[:, 1 + self.n_reg:]
                parts = [hs[:, 0], patches.mean(1)]
                if self.grid:
                    side = int(round(patches.shape[1] ** 0.5))
                    g = patches.transpose(1, 2).reshape(len(x), -1, side, side).float()
                    parts.append(torch.nn.functional.adaptive_avg_pool2d(g, self.grid).flatten(1).to(hs.dtype))
                out.append(torch.cat(parts, -1).float().cpu().numpy())
        return np.concatenate(out).astype(np.float16) if out else np.zeros((0, 2048), np.float16)


SIL_RES = 48
SIL_PCA = 128
SIL_PROBE_PATH = BENCH_OUT / "cache" / "w1" / "grip" / "probe_silhouette.npz"
# grippers whose silhouette-probe state passes PASS_BALANCED_ACC on eval sources with SAM 3.1 masks and
# jittered centres (bench_gripper_state.py silprobe); none do yet, so gripper keys and contact F1 stay None
PASSING_EMBODIMENTS: frozenset[str] = frozenset()


def silhouette_features(robot_mask: np.ndarray, center: np.ndarray, size: float) -> np.ndarray:
    """(T, SIL_RES**2) float32 binary robot-silhouette crops around the gripper. Uses only the robot
    mask (GT render on sources, SAM 3.1 on generated videos), so appearance edits do not move it."""
    m = np.repeat((np.asarray(robot_mask) > 0).astype(np.uint8)[..., None] * 255, 3, -1)
    crops, _ = crop_frames(m, center, size, SIL_RES)
    return (crops[..., 0] > 127).reshape(len(crops), -1).astype(np.float32)


@dataclass
class SilhouetteProbe:
    """Standardise -> PCA -> logistic regression on silhouette crops; ``predict`` returns P(open)."""
    mean: np.ndarray
    std: np.ndarray
    components: np.ndarray
    pca_mean: np.ndarray
    coef: np.ndarray
    bias: float

    @classmethod
    def fit(cls, x: np.ndarray, closed: np.ndarray, c: float = 0.01) -> "SilhouetteProbe":
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression

        mu, sd = x.mean(0), x.std(0) + 1e-3
        xs = (x - mu) / sd
        pca = PCA(SIL_PCA, random_state=0).fit(xs)
        clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(pca.transform(xs), ~np.asarray(closed, bool))
        return cls(mu.astype(np.float32), sd.astype(np.float32), pca.components_.astype(np.float32),
                   pca.mean_.astype(np.float32), clf.coef_[0].astype(np.float32), float(clf.intercept_[0]))

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = (((np.asarray(x, np.float32) - self.mean) / self.std) - self.pca_mean) @ self.components.T
        return 1.0 / (1.0 + np.exp(-(z @ self.coef + self.bias)))

    def save(self, path: Path) -> None:
        np.savez(path, **{k: getattr(self, k) for k in ("mean", "std", "components", "pca_mean", "coef", "bias")})

    @classmethod
    def load(cls, path: Path) -> "SilhouetteProbe":
        z = np.load(path)
        return cls(z["mean"], z["std"], z["components"], z["pca_mean"], z["coef"], float(z["bias"]))


def tracked_centers(arm: ArmTrack, gt_kp: np.ndarray, tracked_kp: np.ndarray) -> np.ndarray:
    """Gripper centre on a generated video: the tracked keypoint nearest the GT centre plus that
    keypoint's GT offset to the centre (the offset is robot kinematics, which edits must preserve)."""
    n = min(len(arm.center), len(gt_kp), len(tracked_kp))
    d = np.linalg.norm(gt_kp[:n] - arm.center[:n, None], axis=-1)
    d[~np.isfinite(d)] = np.inf
    j = int(np.argmin(np.median(d, 0)))
    off = arm.center[:n] - gt_kp[:n, j]
    off = np.where(np.isfinite(off), off, np.nanmedian(off, 0))
    return (tracked_kp[:n, j] + off).astype(np.float32)


def silhouette_openness(probe: SilhouetteProbe, robot_mask: np.ndarray, center: np.ndarray, size: float,
                        usable: np.ndarray) -> np.ndarray:
    """(T,) median-smoothed P(open), NaN where the state is unreadable (``usable`` False)."""
    n = min(len(robot_mask), len(center), len(usable))
    c = np.where(np.isfinite(center[:n]), center[:n], -1e4)
    o = median_smooth(probe.predict(silhouette_features(robot_mask[:n], c, size)))
    return np.where(np.asarray(usable[:n], bool), o, np.nan)


def arm_usable(arm: ArmTrack) -> np.ndarray:
    return arm.valid & (arm.tips_visible if arm.tips_visible is not None else True)


@dataclass
class LinearProbe:
    """Standardise + logistic regression; ``predict`` returns openness = P(open)."""
    mean: np.ndarray
    std: np.ndarray
    coef: np.ndarray
    bias: float

    @classmethod
    def fit(cls, x: np.ndarray, closed: np.ndarray, c: float = 0.05) -> "LinearProbe":
        from sklearn.linear_model import LogisticRegression

        x = np.asarray(x, np.float32)
        mu, sd = x.mean(0), x.std(0) + 1e-6
        clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
        clf.fit((x - mu) / sd, ~np.asarray(closed, bool))
        return cls(mu, sd, clf.coef_[0].astype(np.float32), float(clf.intercept_[0]))

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = ((np.asarray(x, np.float32) - self.mean) / self.std) @ self.coef + self.bias
        return 1.0 / (1.0 + np.exp(-z))

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, std=self.std, coef=self.coef, bias=self.bias)

    @classmethod
    def load(cls, path: Path) -> "LinearProbe":
        z = np.load(path)
        return cls(z["mean"], z["std"], z["coef"], float(z["bias"]))
