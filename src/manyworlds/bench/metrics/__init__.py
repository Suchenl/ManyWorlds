"""W1 metrics: preservation, tracking-based physics checks, and transformation (edit) metrics.

Numpy-only metric functions live in ``preservation`` and ``transformation``; model wrappers
(``trackers``, ``segment``, ``vlm_judge``, DreamSim in ``transformation``) import torch lazily.

Every key below is a ``ScoreRecord.metrics`` key written by ``scripts/bench_score_preservation.py``.
Tracker-derived keys are computed with the primary tracker (CoWTracker); the TAPNext++ re-run writes
the same keys with ``RETEST_SUFFIX`` appended.
"""

from __future__ import annotations

PCK_THRESHOLDS = (0.01, 0.02, 0.05)
PCK_KEYS = {0.01: "pck_0.01", 0.02: "pck_0.02", 0.05: "pck_0.05"}
PCK_MAIN = PCK_KEYS[0.02]
# PCK_gen / PCK_src: the same tracker on the source video is the ceiling (None when the ceiling < PCK_MIN_CEILING)
PCK_NORM_KEYS = {d: f"{k}_norm" for d, k in PCK_KEYS.items()}
PCK_NORM_MAIN = PCK_NORM_KEYS[0.02]
PCK_MIN_CEILING = 0.05

EE_MEAN_ERR = "ee_mean_err"                # mean end-effector error / D
EE_DTW = "ee_dtw"                          # path-averaged DTW cost of end-effector trajectory / D
ROBOT_MASK_IOU = "robot_mask_iou"          # primary robot-geometry key: SAM 3.1 mask vs GT silhouette
ROBOT_MASK_IOU_TEXT = "robot_mask_iou_text"  # SAM 3.1 text concept prompt (appendix)
ROBOT_CONTOUR_DIST = "robot_contour_dist"  # symmetric mean boundary distance / D (SAM box mask vs GT)
# Gripper keys are appendix-only (not in USABLE_GATE_KEYS): the gripper state is not readable from
# benchmark-resolution video. They are None when the source-video aperture does not separate open /
# closed (balanced accuracy < GRIPPER_MIN_SEPARABILITY).
GRIPPER_MIN_SEPARABILITY = 0.8
GRIPPER_PHASE_ACC = "gripper_phase_acc"
GRIPPER_TIMING_ERR = "gripper_timing_err"  # mean |frame offset| of order-matched open/close events
GRIPPER_EVENT_MISS = "gripper_event_miss"  # |#events generated - #events GT|, summed over directions
OBJ_TRAJ_ERR = "obj_traj_err"              # E_obj / D
OBJ_PRESENCE = "obj_presence"              # fraction of GT-present frames with IoU > 0.1
CONTACT_F1 = "contact_f1"                  # object near the tracked gripper base and at rest / moving with it
# gated contact key: ĉ on the generated video vs ĉ measured the same way on the source (vs GT c_t even the
# source scores 0.06-0.78, so CONTACT_F1 is reported only)
CONTACT_F1_VS_SRC = "contact_f1_vs_src"
OBJ_SHAPE_ERR = "obj_shape_err"            # E_shape
OBJ_REST_DISP = "obj_rest_disp"            # passive-object displacement / D in object_at_rest frames
BG_DRIFT = "bg_drift"                      # background grid drift / D (None for wrist/moving cameras)

Q_FID = "q_fid"
Q_STR = "q_str"
VLM_FLOATING_PENETRATION = "vlm_floating_penetration"  # 0/1 flag
VLM_ROBOT_DISTORTION = "vlm_robot_distortion"          # 0/1 flag

TRACKER_KEYS = (
    *PCK_KEYS.values(),
    *PCK_NORM_KEYS.values(),
    EE_MEAN_ERR,
    EE_DTW,
    GRIPPER_PHASE_ACC,
    GRIPPER_TIMING_ERR,
    GRIPPER_EVENT_MISS,
    CONTACT_F1,
    CONTACT_F1_VS_SRC,
    OBJ_REST_DISP,
    BG_DRIFT,
)
SEGMENT_KEYS = (ROBOT_MASK_IOU, ROBOT_MASK_IOU_TEXT, ROBOT_CONTOUR_DIST, OBJ_TRAJ_ERR, OBJ_PRESENCE, OBJ_SHAPE_ERR)
EDIT_KEYS = (Q_FID, Q_STR)
VLM_FAILURE_KEYS = (VLM_FLOATING_PENETRATION, VLM_ROBOT_DISTORTION)

RETEST_SUFFIX = "@tapnextpp"
RETEST_KEYS = tuple(k + RETEST_SUFFIX for k in TRACKER_KEYS)

# Edit family "object", strength strong (category swap, docs/object_family_spec.md section 3): the generated
# object is segmented from its own name, so presence / shape are measured against the source up to scale.
OBJ_PRESENCE_SWAP = "obj_presence_swap"    # source-present frames with a non-empty new-object mask, bbox IoU > 0.1
OBJ_SCALE_RATIO = "obj_scale_ratio"        # median_t sqrt(A_gen,t / A_src,t), gated inside OBJ_SCALE_BAND
OBJ_BBOX_IOU_NORM = "obj_bbox_iou_norm"    # mean bbox IoU after centring on the centroids and undoing the scale
Q_STR_OUTSIDE_OBJ = "q_str_outside_obj"    # DreamSim outside the dilated object region (should stay ~0), report only
VLM_OBJ_IDENTITY_CHANGE = "vlm_obj_identity_change"  # 0/1 flag, report only (judge not validated)
OBJECT_SWAP_KEYS = (OBJ_PRESENCE_SWAP, OBJ_SCALE_RATIO, OBJ_BBOX_IOU_NORM)
OBJECT_FAMILY_KEYS = (*OBJECT_SWAP_KEYS, Q_STR_OUTSIDE_OBJ, VLM_OBJ_IDENTITY_CHANGE)
OBJ_SCALE_BAND = (0.8, 1.25)
# direction of the object-family keys (OBJ_SCALE_RATIO is two-sided: OBJ_SCALE_BAND)
OBJECT_FAMILY_HIGHER_IS_BETTER = {OBJ_PRESENCE_SWAP: True, OBJ_BBOX_IOU_NORM: True, Q_STR_OUTSIDE_OBJ: False,
                                  VLM_OBJ_IDENTITY_CHANGE: False}

W1_KEYS = (*TRACKER_KEYS, *SEGMENT_KEYS, *EDIT_KEYS, *VLM_FAILURE_KEYS, *RETEST_KEYS, *OBJECT_FAMILY_KEYS)

# W1 keys entering the per-sample usable decision (docs/evaluation_protocol.md §5); the rest are reported only.
USABLE_GATE_KEYS = (PCK_MAIN, ROBOT_MASK_IOU, CONTACT_F1_VS_SRC, OBJ_PRESENCE, OBJ_TRAJ_ERR, OBJ_SHAPE_ERR, OBJ_REST_DISP,
                    BG_DRIFT, Q_FID)
APPENDIX_KEYS = (GRIPPER_PHASE_ACC, GRIPPER_TIMING_ERR, GRIPPER_EVENT_MISS)

# Real sources carry W8 pseudo-GT (docs/bench_pseudo_gt.md): keypoint PCK is only reliable at >= 0.05 D there,
# and object-derived keys are scored only where the pseudo-GT object key was accepted.
PCK_MAIN_REAL = PCK_KEYS[0.05]
OBJECT_GT_KEYS = ("object_mask", "object_centroid", "object_at_rest", "object_present", "contact")


def gate_keys(real: bool, family: str | None = None, strength: str | None = None) -> tuple[str, ...]:
    """USABLE_GATE_KEYS with the PCK tolerance that applies to the source (sim GT vs real pseudo-GT).
    object / strong: obj_presence -> obj_presence_swap, obj_shape_err -> obj_scale_ratio + obj_bbox_iou_norm."""
    keys = tuple(PCK_MAIN_REAL if (real and k == PCK_MAIN) else k for k in USABLE_GATE_KEYS)
    if family == "object" and strength == "strong":
        swap = {OBJ_PRESENCE: (OBJ_PRESENCE_SWAP,), OBJ_SHAPE_ERR: (OBJ_SCALE_RATIO, OBJ_BBOX_IOU_NORM)}
        keys = tuple(x for k in keys for x in swap.get(k, (k,)))
    return keys

HIGHER_IS_BETTER = {
    **{k: True for k in PCK_KEYS.values()},
    **{k: True for k in PCK_NORM_KEYS.values()},
    EE_MEAN_ERR: False,
    EE_DTW: False,
    ROBOT_MASK_IOU: True,
    ROBOT_MASK_IOU_TEXT: True,
    ROBOT_CONTOUR_DIST: False,
    GRIPPER_PHASE_ACC: True,
    GRIPPER_TIMING_ERR: False,
    GRIPPER_EVENT_MISS: False,
    OBJ_TRAJ_ERR: False,
    OBJ_PRESENCE: True,
    CONTACT_F1: True,
    CONTACT_F1_VS_SRC: True,
    OBJ_SHAPE_ERR: False,
    OBJ_REST_DISP: False,
    BG_DRIFT: False,
    Q_FID: True,
    Q_STR: True,
    VLM_FLOATING_PENETRATION: False,
    VLM_ROBOT_DISTORTION: False,
}
