"""RoboTwin 2.0 articulated extension: PartNet-Mobility doors, lids and drawers opened by RoboTwin's expert planner.

RoboTwin's own articulated assets carry hand-annotated grasp frames (``model_data.json``
contact points). New PartNet-Mobility instances have none, so ``W4OpenArticulated`` derives them
in the simulator from the target part's collision geometry and joint, using the same convention as
RoboTwin's laptop / microwave annotations (contact frame: -y = approach, z = finger-closing axis):

  door / lid (revolute): grasp the free edge (farthest from the hinge axis) approaching toward the hinge,
                         fingers across the panel thickness; starts ajar so the inner finger fits.
  drawer (prismatic):    grasp the top edge of the (partly pulled) front panel top-down, fingers along the
                         pull axis.

Opening then follows RoboTwin's ``open_laptop`` scheme: repeatedly move to a *leading* contact point
``cp1 = L(q)^-1 L(q + delta) cp0`` that rides on the moving link, so every step drags the part further.

Instance holdout: only instances with ``is_reserved_for_eval(model_id)`` (W2's sha256 unit-hash rule on
``partnet_mobility:<id>``) are used, never an instance RoboTwin already ships. Needs the RoboTwin env inside SAPIEN; the
selection / asset helpers are CPU-only.
"""

from __future__ import annotations
import os

import json
import zipfile
from pathlib import Path

import numpy as np

from manyworlds.bench.sources.common import BENCH_OUT, stable_hash

try:
    from manyworlds.bench.realism.pool import RESERVE_FRACTION, unit_hash
except ImportError:  # W2 absent: same sha256 unit hash and fraction
    import hashlib

    RESERVE_FRACTION = 0.35

    def unit_hash(domain: str, key: str, salt: str = "") -> float:
        return int(hashlib.sha256(f"{salt}{domain}:{key}".encode()).hexdigest()[:8], 16) / 2**32

PM_ROOT = Path(os.path.expandvars("${MANYWORLDS_DATA}/sapien-sim/PartNetMobility"))
ASSETS = BENCH_OUT / "_assets" / "partnet"
INDEX = ASSETS / "index.json"
POOL_DOMAIN = "partnet_mobility"
ROBOTWIN_OBJECTS = Path(os.path.expandvars("${MANYWORLDS_THIRD_PARTY}/benchmark/RoboTwin/assets/objects"))

# PartNet category -> [(kind, joint-name / part-name keywords)], tabletop target size (max extent, m), noun
CATEGORY: dict[str, tuple[list[tuple[str, set[str]]], float, str]] = {
    "Microwave": ([("door", {"door"})], 0.40, "microwave"),
    "Oven": ([("door", {"door"})], 0.40, "oven"),
    "Refrigerator": ([("door", {"door"})], 0.45, "mini fridge"),
    "Dishwasher": ([("door", {"door"})], 0.40, "dishwasher"),
    "WashingMachine": ([("door", {"door"})], 0.40, "washing machine"),
    "Safe": ([("door", {"door"})], 0.32, "safe"),
    "StorageFurniture": ([("drawer", {"drawer"}), ("door", {"door"})], 0.42, "cabinet"),
    "Box": ([("lid", {"lid", "rotation_lid"})], 0.25, "box"),
    "TrashCan": ([("lid", {"lid"})], 0.30, "trash can"),
    "Laptop": ([("lid", {"screen", "lid", "display"})], 0.32, "laptop"),
    "Kettle": ([("lid", {"lid"})], 0.22, "kettle"),
}
VERB = {"door": "Open the door of the {noun}.", "lid": "Lift the lid of the {noun} open.",
        "drawer": "Pull the drawer of the {noun} open."}
MIN_RANGE = {"door": np.deg2rad(60), "lid": np.deg2rad(60), "drawer": 0.25}   # raw joint range (drawer: raw units, pre-scale)

# opening schedule: start ajar (fingers must fit), succeed when opened this far from closed
INIT_OPEN = {"revolute": np.deg2rad(20), "prismatic": 0.30}          # prismatic: fraction of range
SUCCESS_OPEN = {"revolute": np.deg2rad(55), "prismatic": 0.65}
LEAD_DELTA = {"revolute": np.deg2rad(8), "prismatic": 0.025}         # leading contact point offset (rad / m)
HOLD_STIFFNESS = 200.0                                                # target joint drive until the grasp closes
OVERSHOOT = {"revolute": np.deg2rad(10), "prismatic": 0.02}          # lead target beyond the success threshold
EDGE_INSET = 0.03                                                     # contact point inside the free edge (m)
MAX_LEAD_STEPS = 30
JOINT_FRICTION = 0.3


# --------------------------------------------------------------------------- selection (CPU)

def is_reserved_for_eval(model_id: str) -> bool:
    """W2's pool rule applied to PartNet-Mobility instances (W2's own pool has no PartNet domain)."""
    return unit_hash(POOL_DOMAIN, str(model_id)) < RESERVE_FRACTION


POOL_RULE = f"instance holdout: sha256 unit_hash('{POOL_DOMAIN}:<model_id>') < {RESERVE_FRACTION} (W2 realism-pool rule)"


def robotwin_used_ids() -> set[str]:
    return {p.name for p in ROBOTWIN_OBJECTS.glob("*/*") if p.is_dir() and p.name.isdigit()}


def index_zips(index_path: Path = INDEX) -> dict:
    """{model_id: {cat, joints}} from the zips' meta.json / mobility_v2.json (no extraction)."""
    rows = json.loads(index_path.read_text()) if index_path.exists() else {}
    for z in sorted(PM_ROOT.glob("*.zip")):
        mid = z.stem
        if "bbox" in rows.get(mid, {}):
            continue
        try:
            with zipfile.ZipFile(z) as f:
                meta = json.loads(f.read(f"{mid}/meta.json"))
                mob = json.loads(f.read(f"{mid}/mobility_v2.json"))
                bbox = json.loads(f.read(f"{mid}/bounding_box.json"))
        except (zipfile.BadZipFile, KeyError, ValueError, OSError):
            continue                                              # partial download / malformed
        rows[mid] = {"cat": meta.get("model_cat"), "bbox": bbox,
                     "joints": [{"id": j["id"], "joint": j["joint"], "name": j.get("name", ""),
                                 "parts": sorted({p.get("name", "") for p in j.get("parts", [])}),
                                 "limit": j.get("jointData", {}).get("limit", {})} for j in mob]}
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(rows))
    return rows


def _raw_range(j: dict) -> float:
    lim = j["limit"]
    if lim.get("noLimit", False) or "a" not in lim:
        return 0.0
    r = abs(float(lim["b"]) - float(lim["a"]))
    return np.deg2rad(r) if j["joint"] == "hinge" else r


def target_joints(row: dict) -> list[tuple[str, dict]]:
    """[(kind, joint)] candidates of one instance, in category preference order."""
    kinds, _, _ = CATEGORY[row["cat"]]
    out = []
    for kind, words in kinds:
        want = "slider" if kind == "drawer" else "hinge"
        for j in row["joints"]:
            names = {j["name"].lower(), *[p.lower() for p in j["parts"]]}
            if j["joint"] == want and names & words and _raw_range(j) >= MIN_RANGE[kind]:
                out.append((kind, j))
    return out


def select_instances(rows: dict, per_category: dict[str, int]) -> list[dict]:
    """Eval-reserved, RoboTwin-unused instances with a usable target joint; stable-hash order per category.
    Multi-lid boxes are skipped (the other flaps block the grasp)."""
    used = robotwin_used_ids()
    picks = []
    for cat, n in per_category.items():
        cands = []
        for mid, row in rows.items():
            if row["cat"] != cat or mid in used or not is_reserved_for_eval(mid):
                continue
            tj = target_joints(row)
            if not tj:
                continue
            if cat == "Box" and sum(j["joint"] == "hinge" for j in row["joints"]) > 1:
                continue
            kind, j = tj[stable_hash(f"pm-joint:{mid}") % len(tj)] if cat != "StorageFurniture" else tj[0]
            ext = np.asarray(row["bbox"]["max"], float) - np.asarray(row["bbox"]["min"], float)
            size = CATEGORY[cat][1]
            cands.append({"model_id": mid, "category": cat, "kind": kind, "joint": f"joint_{j['id']}",
                          "link": f"link_{j['id']}", "joint_name": j["name"], "part": j["parts"],
                          "scale": round(size / float(ext.max()), 5), "noun": CATEGORY[cat][2]})
        cands.sort(key=lambda c: stable_hash(f"pm:{c['model_id']}"))
        picks += cands[:n]
    return picks


def prepare_asset(model_id: str) -> Path:
    """Unzip one instance to outputs/bench/_assets/partnet/<id>/ (idempotent)."""
    d = ASSETS / model_id
    if (d / "mobility.urdf").exists():
        return d
    with zipfile.ZipFile(PM_ROOT / f"{model_id}.zip") as f:
        f.extractall(ASSETS)
    return d


def task_name(inst: dict) -> str:
    return f"open_{inst['kind']}_{inst['category'].lower()}"


def instruction(inst: dict) -> str:
    return VERB[inst["kind"]].format(noun=inst["noun"])


# --------------------------------------------------------------------------- simulator geometry

def _link_world_vertices(link) -> np.ndarray:
    import sapien

    pose = link.get_entity_pose() if hasattr(link, "get_entity_pose") else link.entity.get_pose()
    pts = []
    for s in link.get_collision_shapes():
        M = (pose * s.get_local_pose()).to_transformation_matrix()
        if hasattr(s, "get_vertices"):
            v = np.asarray(s.get_vertices(), np.float64) * np.asarray(s.get_scale(), np.float64)
        elif hasattr(s, "get_half_size"):
            h = np.asarray(s.get_half_size(), np.float64)
            v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64) * h
        else:
            continue
        pts.append(v @ M[:3, :3].T + M[:3, 3])
    del sapien
    v = np.concatenate(pts) if pts else np.zeros((0, 3))
    return v[np.isfinite(v).all(1)]


def _joint_axis(joint) -> tuple[np.ndarray, np.ndarray]:
    """(unit axis, point on axis) in world; PhysX joints act along / about their frame's x axis."""
    M = joint.get_global_pose().to_transformation_matrix()
    return M[:3, 0] / np.linalg.norm(M[:3, 0]), M[:3, 3].copy()


def _drawer_handle(V: np.ndarray, pull: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(grasp point, finger-closing axis) on a handle protruding >= 1 cm from the drawer front, else None.
    The closing axis crosses the bar: vertical for a horizontal bar, horizontal for a vertical one."""
    proj = V @ pull
    front = V[proj >= proj.max() - 0.03]
    tip = V[proj >= proj.max() - 0.006]
    e1 = np.cross([0, 0, 1.0], pull)
    e1 /= np.linalg.norm(e1)
    e2 = np.array([0, 0, 1.0])
    W, H = np.ptp(front @ e1), np.ptp(front @ e2)
    w, h = np.ptp(tip @ e1), np.ptp(tip @ e2)
    protrude = proj.max() - np.median(front @ pull)
    if len(tip) < 4 or protrude < 0.01 or (w > 0.7 * W and h > 0.7 * H):
        return None
    c = tip.mean(0) - 0.008 * pull
    return c, (e2 if w >= h else e1)


def _frame(approach: np.ndarray, closing: np.ndarray, p: np.ndarray) -> np.ndarray:
    """RoboTwin contact-point matrix: y = -approach, z = finger-closing axis (made orthogonal), x = y x z."""
    y = -approach / np.linalg.norm(approach)
    z = closing - (closing @ y) * y
    z /= np.linalg.norm(z)
    C = np.eye(4)
    C[:3, 0], C[:3, 1], C[:3, 2], C[:3, 3] = np.cross(y, z), y, z, p
    return C


def make_task_class():
    """Build the Base_Task subclass inside the RoboTwin env (cwd = RoboTwin root, envs importable)."""
    import sapien
    from envs._base_task import Base_Task
    from envs.utils import ArmTag
    from envs.utils.actor_utils import ArticulationActor

    class W4OpenArticulated(Base_Task):
        w4_inst: dict = {}

        def setup_demo(self, **kwargs):
            super()._init_task_env_(**kwargs)

        # ---- helpers
        def _q(self) -> np.ndarray:
            return np.asarray(self.w4_art.get_qpos(), np.float64)

        def _set_target_q(self, value: float) -> None:
            q = self._q()
            q[self.w4_ti] = value
            self.w4_art.set_qpos(q)

        def opening(self) -> float:
            """Opening from the closed limit (rad or m), >= 0 when opening."""
            return float((self._q()[self.w4_ti] - self.w4_closed) * self.w4_sign)

        def w4_art_state(self) -> dict:
            return {"qpos": self._q(), "opening": self.opening()}

        # ---- scene
        def load_actors(self):
            inst = self.w4_inst
            d = ASSETS / inst["model_id"]
            loader = self.scene.create_urdf_loader()
            loader.scale = inst["scale"]
            loader.fix_root_link = True
            loader.load_multiple_collisions_from_file = True
            art = loader.load_multiple(str(d / "mobility.urdf"))[0][0]
            art.set_root_pose(sapien.Pose([0, 0, 0], [1, 0, 0, 0]))
            art.set_name(f"pm_{inst['model_id']}")
            self.w4_art = art
            joints = art.get_active_joints()
            names = [j.get_name() for j in joints]
            ti = names.index(inst["joint"])
            self.w4_ti, self.w4_joint = ti, joints[ti]
            self.w4_link = self.w4_joint.get_child_link()
            prismatic = "prismatic" in str(self.w4_joint.type).lower()
            self.w4_type = "prismatic" if prismatic else "revolute"
            limits = np.asarray([j.get_limits()[0] for j in joints], np.float64)
            limits = np.nan_to_num(limits, posinf=0.0, neginf=0.0)
            base_links = [ln for ln in art.get_links() if ln is not self.w4_link]

            def centroid_gap(i: int, value: float) -> float:
                q = np.asarray(art.get_qpos(), np.float64)
                q[i] = value
                art.set_qpos(q)
                child = joints[i].get_child_link()
                v = _link_world_vertices(child)
                rest = np.concatenate([_link_world_vertices(ln) for ln in art.get_links() if ln is not child])
                return float(np.linalg.norm(v.mean(0) - rest.mean(0)))

            # closed end of every joint: the limit at q = 0 (PartNet's modelled rest state) when there is one,
            # else the limit whose child sits closest to the rest of the object
            closed = np.zeros(len(joints))
            art.set_qpos(np.clip(np.zeros(len(joints)), limits[:, 0], limits[:, 1]))
            for i in range(len(joints)):
                lo, hi = limits[i]
                if hi - lo < 1e-6 or abs(lo) < 1e-4:
                    closed[i] = lo
                elif abs(hi) < 1e-4:
                    closed[i] = hi
                else:
                    closed[i] = lo if centroid_gap(i, lo) <= centroid_gap(i, hi) else hi
                q = np.asarray(art.get_qpos(), np.float64)
                q[i] = closed[i]
                art.set_qpos(q)
            lo, hi = limits[ti]
            self.w4_closed, self.w4_sign = float(closed[ti]), (1.0 if closed[ti] == lo else -1.0)
            rng = hi - lo
            if prismatic:
                init, succ, delta = INIT_OPEN["prismatic"] * rng, SUCCESS_OPEN["prismatic"] * rng, LEAD_DELTA["prismatic"]
            else:
                init = min(INIT_OPEN["revolute"], 0.3 * rng)
                succ = min(SUCCESS_OPEN["revolute"], 0.8 * rng)
                delta = LEAD_DELTA["revolute"]
            self.w4_init, self.w4_success = float(init), float(succ)
            # lead a little past the threshold so the settle after release does not undo success
            self.w4_goal = float(min(succ + OVERSHOOT[self.w4_type], 0.95 * rng))
            q0 = closed.copy()
            q0[ti] = self.w4_closed + self.w4_sign * init
            art.set_qpos(q0)

            # geometry at identity root pose (link-frame contact points are invariant to root placement)
            V = _link_world_vertices(self.w4_link)
            body = np.concatenate([_link_world_vertices(ln) for ln in base_links])
            axis, pivot = _joint_axis(self.w4_joint)
            self.w4_debug = {"n_part_vertices": int(len(V)), "n_body_vertices": int(len(body)),
                             "axis": axis.tolist(), "pivot": pivot.tolist()}
            if len(V) < 8 or len(body) < 8 or not (np.isfinite(axis).all() and np.isfinite(pivot).all()):
                raise ValueError(f"degenerate articulated geometry {self.w4_debug}")
            L0 = self.w4_link.get_entity_pose().to_transformation_matrix()
            if prismatic:
                pull = axis * self.w4_sign                                     # +opening moves along pull
                proj = V @ pull
                front = V[proj >= proj.max() - 0.02]
                top = front[:, 2].max()
                p = np.array([np.median(front[:, 0]), np.median(front[:, 1]), top - EDGE_INSET])
                p -= (p @ pull - proj.max() + 0.008) * pull                    # mid panel thickness
                frames = []
                handle = _drawer_handle(V, pull)
                if handle is not None:   # preferred: horizontal approach onto a protruding handle bar
                    c, closing = handle
                    frames += [_frame(-pull, s * closing, c) for s in (1, -1)]
                # fallbacks: top-down / 45 deg pitched pinch of the front panel top edge
                frames += [_frame(np.array([0, 0, -1.0]), s * pull, p) for s in (1, -1)]
                pitched = -pull - np.array([0, 0, 1.0])
                frames += [_frame(pitched / np.linalg.norm(pitched), s * pull, p) for s in (1, -1)]
                outward = pull
            else:
                r = V - pivot
                r_perp = r - np.outer(r @ axis, axis)
                dist = np.linalg.norm(r_perp, axis=1)
                edge = dist >= 0.92 * dist.max()
                ax_c = r[edge] @ axis
                u = r_perp[edge].mean(0)
                if np.linalg.norm(u) < 1e-6:
                    raise ValueError(f"no free edge off the hinge axis {self.w4_debug}")
                u /= np.linalg.norm(u)
                inset = min(EDGE_INSET, 0.25 * dist.max())
                p = pivot + 0.5 * (ax_c.min() + ax_c.max()) * axis + (dist.max() - inset) * u
                n = np.cross(axis, u)
                frames = [_frame(-u, s * n, p) for s in (1, -1)]
                if abs(axis[2]) > 0.9:   # side-hinged door: top-down fallback on the top edge at the free corner
                    up = axis * np.sign(axis[2])
                    top_ax = (r[edge] @ up).max()
                    pt = pivot + (top_ax - inset) * up + (dist.max() - inset) * u
                    frames += [_frame(np.array([0, 0, -1.0]), s * n, pt) for s in (1, -1)]
                # doors face the robot with their outward normal; lids with their free edge
                if inst["kind"] == "lid":
                    outward = u
                else:
                    outward = n if n @ (V.mean(0) - body.mean(0)) >= 0 else -n
            q1 = q0.copy()
            q1[ti] += self.w4_sign * delta
            art.set_qpos(q1)
            L1 = self.w4_link.get_entity_pose().to_transformation_matrix()
            art.set_qpos(q0)
            lead = np.linalg.inv(L0) @ L1                                      # constant for 1-DoF joints
            # contact points per frame pair (in preference order): 2 grasp ids then their 2 lead ids
            local = [np.linalg.inv(L0) @ F for F in frames]
            cps, self.w4_pairs = [], []
            for i in range(0, len(local), 2):
                g = [len(cps), len(cps) + 1]
                cps += local[i:i + 2]
                self.w4_pairs.append((g, [len(cps), len(cps) + 1]))
                cps += [lead @ c for c in local[i:i + 2]]
            if not all(np.isfinite(c).all() for c in cps):
                self.w4_debug.update(L0=L0.tolist(), L1=L1.tolist(), F0=frames[0].tolist(), p=np.asarray(p).tolist())
                raise ValueError(f"non-finite contact frames {self.w4_debug}")
            lname = self.w4_link.get_name()
            config = {"scale": 1.0, "contact_points": [{"matrix": c.tolist(), "base": lname} for c in cps],
                      "target_points": [], "functional_points": [], "extents": (body.max(0) - body.min(0)).tolist()}

            # face the robot (-y), random yaw jitter, random table position, rest on the table
            o = np.array([outward[0], outward[1], 0.0])
            yaw = np.arctan2(-1.0, 0.0) - np.arctan2(o[1], o[0]) if np.linalg.norm(o) > 1e-3 else 0.0
            yaw += np.random.uniform(-0.25, 0.25)
            R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
            allv = np.concatenate([V, body]) @ R.T
            ctr = (allv.max(0) + allv.min(0)) / 2
            x, y = np.random.uniform(-0.08, 0.08), np.random.uniform(0.06, 0.14)
            if inst.get("arm") == "left":
                x = -abs(x) - 0.04
            elif inst.get("arm") == "right":
                x = abs(x) + 0.04
            t = np.array([x - ctr[0], y - ctr[1], 0.741 + self.table_z_bias + 0.002 - allv[:, 2].min()])
            quat = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
            art.set_root_pose(sapien.Pose(t, quat))
            art.set_qpos(q0)
            for i, j in enumerate(joints):
                if i == ti:   # held ajar until grasped (play_once frees it); friction keeps it from falling shut
                    j.set_drive_properties(stiffness=HOLD_STIFFNESS, damping=50.0)
                    j.set_drive_target(float(q0[i]))
                    j.set_friction(JOINT_FRICTION)
                else:
                    j.set_drive_properties(stiffness=1e4, damping=100.0)
                    j.set_drive_target(float(q0[i]))
            for ln in art.get_links():
                ln.set_mass(0.05 if ln is self.w4_link else 1.0)
            self.w4_actor = ArticulationActor(art, config)
            self.w4_actor.set_mass(0.05, [lname])
            footprint = allv + t
            self.prohibited_area.append([footprint[:, 0].min() - 0.02, footprint[:, 1].min() - 0.02,
                                         footprint[:, 0].max() + 0.02, footprint[:, 1].max() + 0.02])
            self.w4_meta = {"model_id": inst["model_id"], "category": inst["category"], "kind": inst["kind"],
                            "joint": inst["joint"], "link": lname, "joint_type": self.w4_type,
                            "joint_index": ti, "joint_names": names, "limits": limits.tolist(),
                            "closed_q": closed.tolist(), "open_sign": self.w4_sign, "init_opening": self.w4_init,
                            "success_opening": self.w4_success, "scale": inst["scale"], "yaw": float(yaw),
                            **self.w4_debug}

        def play_once(self):
            gp = self.w4_actor.get_contact_point(0, "list")
            arm = ArmTag(self.w4_inst.get("arm") or ("left" if gp[0] < 0 else "right"))
            self.arm_tag = arm
            self.w4_trace = []
            grasp_ids, lead_ids = self.w4_pairs[0]
            # pick the first pair with a plannable grasp. Replay (need_plan=False) ignores contact ids and
            # consumes the stored paths, and this probe stores nothing, so it only runs while planning.
            for k, (g_ids, l_ids) in enumerate(self.w4_pairs if self.need_plan else []):
                pose = self.choose_grasp_pose(self.w4_actor, arm_tag=arm, pre_dis=0.08, contact_point_id=g_ids)
                grasp_ids, lead_ids = g_ids, l_ids
                if (pose is None or pose[0] is None) and k + 1 < len(self.w4_pairs):
                    self.w4_trace.append(("no_grasp_pose", k, 0.0))
                    continue
                break
            self.move(self.grasp_actor(self.w4_actor, arm_tag=arm, pre_grasp_dis=0.08, contact_point_id=grasp_ids))
            self.w4_joint.set_drive_properties(stiffness=0.0, damping=1.0)
            last = self.opening()
            self.w4_trace.append(("grasp", bool(self.plan_success), round(last, 4)))
            for _ in range(MAX_LEAD_STEPS):
                self.move(self.grasp_actor(self.w4_actor, arm_tag=arm, pre_grasp_dis=0.0, grasp_dis=0.0,
                                           contact_point_id=lead_ids))
                self.w4_trace.append(("lead", bool(self.plan_success), round(self.opening(), 4)))
                now = self.opening()
                if not self.plan_success or now >= self.w4_goal:
                    break
                if now - last <= (1e-3 if self.w4_type == "revolute" else 5e-4):
                    break
                last = now
            if self.plan_success and self.check_success():
                self.move(self.open_gripper(arm_tag=arm))
                self.w4_trace.append(("release", bool(self.plan_success), round(self.opening(), 4)))
                # back off along the approach axis: a vertical lift drags bottom-hinged doors shut.
                # Optional: a failed plan is stored in the path too, so replay makes the same choice.
                self.move(self.move_by_displacement(arm_tag=arm, z=0.07, move_axis="arm"))
                self.w4_trace.append(("retreat", bool(self.plan_success), round(self.opening(), 4)))
                self.plan_success = True
            self.info["info"] = {"{A}": f"{self.w4_inst['category']}/{self.w4_inst['model_id']}", "{a}": str(arm)}
            return self.info

        def check_success(self):
            return self.opening() >= self.w4_success

        def get_instruction(self):
            return instruction(self.w4_inst)

    return W4OpenArticulated


# --------------------------------------------------------------------------- plan

def build_art_plan(instances: list[dict], configs: list[str], scenes=("clean", "randomized"),
                   cameras=("head", "left", "right"), max_seeds: int = 8, offset: int = 0) -> list[dict]:
    """One job per instance; configs cycle so each config gets a mix of kinds; scene and camera rotate
    with the same (config index + instance index) scheme as the frozen broad tier. ``offset`` continues
    the cycle after already-planned jobs."""
    from manyworlds.bench.sources import robotwin as rt

    jobs = []
    for k, inst in enumerate(instances, start=offset):
        ci = k % len(configs)
        config = configs[ci]
        scene, cam = scenes[(ci + k) % 2], cameras[(ci + k) % 3]
        task = task_name(inst)
        base = 100_000 + stable_hash(f"robotwin_art:{config}:{inst['model_id']}") % 800_000
        jobs.append({
            "job_id": f"{config}-{task}-pm{inst['model_id']}-{scene}-art0", "config": config,
            "embodiment": rt.embodiment_arg(config), "task": task, "interaction_type": "articulated",
            "scene": scene, "camera": cam, "cameras": [cam], "tier": "broad", "rank": 0,
            "seeds": list(range(base, base + max_seeds)), "published_episode": None, "published_dir": "",
            "heterogeneous": rt.is_heterogeneous(config), "pool_rule": f"new_collection; {POOL_RULE}",
            # a wrist view must film the acting arm: pin the arm and put the object on its side
            "art": {**inst, "arm": cam if cam in ("left", "right") else None},
        })
    return jobs
