"""Recorded robot state / action of a bench source, read back from the original episode.

``read_signals(source)`` takes a ``source.json`` record (``outputs/bench/sources/<id>/source.json``)
and returns per-source-frame arrays aligned with ``source.mp4`` (row t = source video frame t), using
the episode locator each source builder wrote into ``extra`` (``episode_key``, ``clip``, tar / HDF5
paths). One reader per domain; the source builders themselves are not re-run.

``action_kind`` says where the action comes from:
  * ``recorded``: the dataset's own action / command stream.
  * ``next_state``: the dataset ships no action; action[t] = state[t + 1] of the listed channels
    (last row repeated). RoboTwin uses this convention for its joint targets.
  * ``mixed``: per-channel, see ``provenance["action_channels"]``.
"""

from __future__ import annotations

import io
import json
import re
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np


class SignalsUnavailable(RuntimeError):
    """The source's original episode carries no readable action / state (or cannot be located)."""


@dataclass
class Signals:
    state: np.ndarray                 # (T, Ds) float32, T = source clip frames
    action: np.ndarray                # (T, Da) float32
    state_names: list[str]
    action_names: list[str]
    action_kind: str                  # recorded | next_state | mixed
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        self.state = np.asarray(self.state, np.float32).reshape(len(self.state), -1)
        self.action = np.asarray(self.action, np.float32).reshape(len(self.action), -1)
        if len(self.state_names) != self.state.shape[1] or len(self.action_names) != self.action.shape[1]:
            raise ValueError(f"names/dims mismatch: state {self.state.shape} {len(self.state_names)}, "
                             f"action {self.action.shape} {len(self.action_names)}")


# --------------------------------------------------------------------------- helpers

def clip_range(src: dict) -> tuple[int, int]:
    """[start, start + num_frames) of the source video inside the original episode.

    ``extra.dataset_clip`` (``dataset_sources.pipeline.clip_staged``) is relative to the staged video, which itself
    starts at ``extra.clip.start``."""
    ex = src.get("extra") or {}
    s = int((ex.get("clip") or {}).get("start", 0)) + int((ex.get("dataset_clip") or {}).get("start", 0))
    return s, s + int(src["num_frames"])


def next_state(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    return np.concatenate([x[1:], x[-1:]], 0) if len(x) else x


def _names(feat: dict, col: str, dim: int) -> list[str]:
    nm = feat.get("names")
    if isinstance(nm, dict):
        nm = [n for v in nm.values() for n in (v if isinstance(v, list) else [v])]
    if isinstance(nm, list) and len(nm) == dim and all(isinstance(n, str) for n in nm):
        return list(nm)
    return [f"{col}[{i}]" for i in range(dim)]


def _stack_cols(df, cols: list[str], feats: dict) -> tuple[np.ndarray, list[str]]:
    parts, names = [], []
    for c in cols:
        a = np.stack([np.asarray(v, np.float64).reshape(-1) for v in df[c].to_numpy()])
        parts.append(a)
        names += _names(feats.get(c, {}), c, a.shape[1])
    return np.concatenate(parts, 1), names


def _window(arr: np.ndarray, s: int, e: int, what: str) -> np.ndarray:
    if len(arr) < e:
        if len(arr) >= e - 1 and len(arr) > s:     # one missing trailing row: repeat the last one
            arr = np.concatenate([arr, arr[-1:].repeat(e - len(arr), 0)], 0)
        else:
            raise SignalsUnavailable(f"{what}: {len(arr)} rows < clip end {e}")
    return arr[s:e]


def lerobot_v21_episode(root: Path, ep: int, s: int, e: int, df=None,
                        state_cols: list[str] | None = None, action_cols: list[str] | None = None) -> Signals:
    """State = ``observation.state`` (else every ``observation.state.*`` column), action = ``action``
    (else every ``action.*`` column), in info.json feature order."""
    import pandas as pd

    info = json.loads((root / "meta" / "info.json").read_text())
    feats = info["features"]
    path = None
    if df is None:
        chunk = ep // int(info.get("chunks_size", 1000))
        path = root / info["data_path"].format(episode_chunk=chunk, episode_index=ep)
        df = pd.read_parquet(path)
    if "frame_index" in df.columns:
        df = df.sort_values("frame_index")
    num = [k for k, v in feats.items() if v.get("dtype") not in ("video", "image", "string")]
    if state_cols is None:
        state_cols = ["observation.state"] if "observation.state" in num else [k for k in num if k.startswith("observation.state.")]
    if action_cols is None:
        action_cols = ["action"] if "action" in num else [k for k in num if k.startswith("action.")]
    if not state_cols or not action_cols:
        raise SignalsUnavailable(f"{root}: no state ({state_cols}) or action ({action_cols}) columns")
    st, sn = _stack_cols(df, state_cols, feats)
    ac, an = _stack_cols(df, action_cols, feats)
    return Signals(_window(st, s, e, "state"), _window(ac, s, e, "action"), sn, an, "recorded",
                   {"format": "lerobot_v2.1", "root": str(root), "episode_index": ep, "parquet": str(path) if path else None,
                    "state_columns": state_cols, "action_columns": action_cols, "rows": [s, e]})


def _h5_concat(h, keys: list[str], s: int, e: int) -> tuple[np.ndarray, list[str], list[str]]:
    parts, names, used = [], [], []
    T = None
    for k in keys:
        if k not in h:
            continue
        a = h[k][()]
        if a.size == 0:
            continue
        a = a.reshape(len(a), -1).astype(np.float64)
        T = len(a) if T is None else T
        if len(a) != T:
            continue
        parts.append(a)
        used.append(k)
        names += [f"{k}[{i}]" for i in range(a.shape[1])]
    if not parts:
        raise SignalsUnavailable(f"none of {keys} present")
    return _window(np.concatenate(parts, 1), s, e, "/".join(used)), names, used


# --------------------------------------------------------------------------- per domain

ROBOCASA_STATE = (["base_position.x", "base_position.y", "base_position.z"]
                  + [f"base_rotation.q{i}" for i in range(4)]
                  + ["eef_position_rel.x", "eef_position_rel.y", "eef_position_rel.z"]
                  + [f"eef_rotation_rel.q{i}" for i in range(4)] + ["gripper_qpos.0", "gripper_qpos.1"])
ROBOCASA_ACTION = ([f"base_motion.{i}" for i in range(4)] + ["control_mode"]
                   + ["eef_position.x", "eef_position.y", "eef_position.z"]
                   + ["eef_rotation.x", "eef_rotation.y", "eef_rotation.z"] + ["gripper_close"])


def read_robocasa(src: dict) -> Signals:
    """RoboCasa365 LeRobot tar; the builder cached the episode parquet next to ``states_file``.
    Names follow the tar's ``meta/modality.json`` (constant across RoboCasa365 tasks)."""
    import pandas as pd

    ex = src["extra"]
    ep = int(ex["episode_index"])
    s, e = clip_range(src)
    pq = Path(ex.get("states_file", "")).parent / f"episode_{ep:06d}.parquet"
    if pq.is_file():
        df = pd.read_parquet(pq)
        where = str(pq)
    else:
        member = f"data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet"
        with tarfile.open(ex["tar"]) as tf:
            m = None
            while True:
                m = tf.next()
                if m is None or m.name.endswith(member):
                    break
                tf.members = []
            if m is None:
                raise SignalsUnavailable(f"{ex['tar']}: no {member}")
            df = pd.read_parquet(io.BytesIO(tf.extractfile(m).read()))
        where = f"{ex['tar']}::{member}"
    df = df.sort_values("frame_index")
    st = np.stack(df["observation.state"].to_numpy())
    ac = np.stack(df["action"].to_numpy())
    sn = ROBOCASA_STATE if st.shape[1] == len(ROBOCASA_STATE) else [f"observation.state[{i}]" for i in range(st.shape[1])]
    an = ROBOCASA_ACTION if ac.shape[1] == len(ROBOCASA_ACTION) else [f"action[{i}]" for i in range(ac.shape[1])]
    return Signals(_window(st, s, e, "state"), _window(ac, s, e, "action"), sn, an, "recorded",
                   {"format": "robocasa365 lerobot parquet", "file": where, "episode_index": ep, "rows": [s, e]})


def read_droid(src: dict) -> Signals:
    from manyworlds.bench.sources.droid import ROOT

    ep = int(src["extra"]["episode_key"].rsplit("_", 1)[-1])
    s, e = clip_range(src)
    return lerobot_v21_episode(ROOT, ep, s, e)


def _lerobot21_root(domain: str) -> Path:
    from manyworlds.bench.sources_extra import lerobot21 as L

    return {"robocoin": L.ROBOCOIN_ROOT, "galaxea": L.GALAXEA_ROOT, "realsource": L.REALSOURCE_ROOT,
            "dexora": L.DEXORA_ROOT}[domain]


def read_lerobot21(src: dict) -> Signals:
    """RoboCOIN / Galaxea / RealSource / Dexora (LeRobot v2.1, ``episode_key`` = ``<task dir>/episode_N``)."""
    task_dir, ep = src["extra"]["episode_key"].rsplit("/", 1)
    s, e = clip_range(src)
    return lerobot_v21_episode(_lerobot21_root(src["domain"]) / task_dir, int(ep.rsplit("_", 1)[-1]), s, e)


def read_agibot(src: dict) -> Signals:
    import h5py

    from manyworlds.bench.sources_extra.agibot import SLICE

    task, ep = src["extra"]["episode_key"].split("/")
    s, e = clip_range(src)
    f = SLICE / "proprio_stats" / task / ep / "proprio_stats.h5"
    if not f.is_file():
        raise SignalsUnavailable(f"missing {f}")
    groups = ["joint/position", "effector/position", "end/position", "end/orientation", "head/position", "waist/position"]
    with h5py.File(f, "r") as h:
        st, sn, su = _h5_concat(h, [f"state/{g}" for g in groups], s, e)
        ac, an, au = _h5_concat(h, [f"action/{g}" for g in groups] + ["action/robot/velocity"], s, e)
    return Signals(st, ac, sn, an, "recorded", {"format": "agibot proprio_stats.h5", "file": str(f),
                                                "state_keys": su, "action_keys": au, "rows": [s, e]})


def read_robomind2(src: dict) -> Signals:
    import h5py

    from manyworlds.bench.sources.robomind2 import ROOT

    task, ep = src["extra"]["episode_key"].split("/")
    s, e = clip_range(src)
    f = ROOT / task / "success_episodes" / ep / "data" / "trajectory.hdf5"
    keys = ["arm_left_position_align", "arm_right_position_align", "end_effector_left_position_align",
            "end_effector_right_position_align", "head_position_align", "chassis_twist_align"]
    with h5py.File(f, "r") as h:
        st, sn, su = _h5_concat(h, [f"puppet/{k}/data" for k in keys], s, e)
        ac, an, au = _h5_concat(h, [f"master/{k}/data" for k in keys], s, e)
    return Signals(st, ac, sn, an, "recorded", {"format": "robomind2 trajectory.hdf5 (puppet = state, master = action)",
                                                "file": str(f), "state_keys": su, "action_keys": au, "rows": [s, e]})


def read_rh20t(src: dict) -> Signals:
    """TCP pose in the robot base frame (``transformed/tcp_base.npy``) + gripper width; RH20T ships no
    per-frame action, so the TCP action is the next frame's pose and the gripper action is the
    recorded ``gripper_command``. Sampled at this camera's colour timestamps."""
    from manyworlds.bench.sources_extra.rh20t import RGB_ROOT, _nearest, _series

    ex = src["extra"]
    cfg, trial = ex["episode_key"].split("/", 1)
    serial = src["camera"].replace("cam_", "", 1)
    d = RGB_ROOT / f"RH20T_{cfg}" / trial
    s, e = clip_range(src)
    stamps = np.asarray(np.load(d / f"cam_{serial}" / "timestamps.npy", allow_pickle=True).item()["color"], np.int64)
    st_ms = _window(stamps, s, e, "timestamps")
    tcp = np.load(d / "transformed" / "tcp_base.npy", allow_pickle=True).item()
    key = serial if serial in tcp else sorted(tcp)[0]
    if isinstance(tcp[key], list) and not any(e.get("tcp") is not None for e in tcp[key]):
        raise SignalsUnavailable(f"rh20t {cfg}/{trial}: tcp_base.npy has no TCP values (all None)")
    t_st, t_v = _series(tcp, key, "tcp")
    grip = np.load(d / "transformed" / "gripper.npy", allow_pickle=True).item()
    gkey = serial if serial in grip else sorted(grip)[0]
    g_st, g_v = _series(grip, gkey, None)
    pose = np.stack([np.asarray(t_v[i], np.float64)[:7] for i in _nearest(t_st, st_ms)])
    gi = _nearest(g_st, st_ms)
    width = np.array([float(np.atleast_1d(np.asarray(g_v[i]["gripper_info"], dtype=object))[0]) for i in gi]) / 1000.0
    cmd = np.array([float(np.atleast_1d(np.asarray(g_v[i]["gripper_command"], dtype=object))[0]) for i in gi]) / 1000.0
    pn = ["tcp_base.x", "tcp_base.y", "tcp_base.z", "tcp_base.qw", "tcp_base.qx", "tcp_base.qy", "tcp_base.qz"]
    return Signals(np.concatenate([pose, width[:, None]], 1), np.concatenate([next_state(pose), cmd[:, None]], 1),
                   pn + ["gripper_width_m"], [f"next_{n}" for n in pn] + ["gripper_command_m"], "mixed",
                   {"format": "rh20t transformed/*.npy", "trial": str(d), "tcp_key": key, "gripper_key": gkey,
                    "action_channels": {"tcp": "next_state", "gripper": "recorded gripper_command (mm/1000)"},
                    "quaternion_order": "as stored in tcp_base.npy (assumed w,x,y,z; unverified)", "rows": [s, e]})


def read_table30(src: dict) -> Signals:
    """RoboChallenge Table30 ``states*.jsonl`` (no action stream; action = next state of joints + gripper)."""
    from manyworlds.bench.sources_extra import table30 as T

    task, ep = src["extra"]["episode_key"].split("/")
    s, e = clip_range(src)
    idx = T.task_index(task)
    members = sorted(k for k in idx if f"/{ep}/states/" in k and k.endswith(".jsonl"))
    if not members:
        raise SignalsUnavailable(f"table30 {task}/{ep}: no states jsonl")
    sts, sns, acts, ans = [], [], [], []
    for m in members:
        arm = m.split("/")[-1].replace("_states.jsonl", "").replace("states.jsonl", "").strip("_")
        pre = f"{arm}." if arm else ""
        rows = T._jsonl(T._read(task, idx[m]))
        cols_state = [k for k in ("joint_positions", "end_effector_pose", "gripper_width", "gripper") if k in rows[0]]
        cols_act = [k for k in ("joint_positions", "gripper_width", "gripper") if k in rows[0]]

        def mat(cols):
            out, nm = [], []
            for c in cols:
                a = np.array([np.atleast_1d(np.asarray(r[c], np.float64)) for r in rows])
                out.append(a)
                nm += [f"{pre}{c}[{i}]" for i in range(a.shape[1])]
            return np.concatenate(out, 1), nm
        st, sn = mat(cols_state)
        ac, an = mat(cols_act)
        sts.append(_window(st, s, e, m))
        sns += sn
        acts.append(next_state(_window(ac, s, e, m)))
        ans += [f"next_{n}" for n in an]
    return Signals(np.concatenate(sts, 1), np.concatenate(acts, 1), sns, ans, "next_state",
                   {"format": "table30 states jsonl (tar member)", "members": members, "rows": [s, e]})


def read_oxe_bridge(src: dict) -> Signals:
    import pandas as pd

    from manyworlds.bench.sources_extra.oxe import BRIDGE

    ep = int(re.search(r"ep(\d+)", src["extra"]["episode_key"]).group(1))
    meta = pd.read_parquet(BRIDGE / "meta/episodes/chunk-000/file-000.parquet",
                           columns=["episode_index", "data/chunk_index", "data/file_index"])
    r = meta[meta["episode_index"] == ep].iloc[0]
    f = BRIDGE / f"data/chunk-{int(r['data/chunk_index']):03d}/file-{int(r['data/file_index']):03d}.parquet"
    df = pd.read_parquet(f, filters=[("episode_index", "=", ep)])
    s, e = clip_range(src)
    sig = lerobot_v21_episode(BRIDGE, ep, s, e, df=df, state_cols=["observation.state"], action_cols=["action"])
    sig.provenance.update({"format": "lerobot_v3.0 (BridgeData V2)", "parquet": str(f)})
    return sig


def read_yam(src: dict) -> Signals:
    import pandas as pd

    from manyworlds.bench.sources_extra.yam import ROOT

    ep = int(re.search(r"ep(\d+)", src["extra"]["episode_key"]).group(1))
    meta = pd.concat([pd.read_parquet(f, columns=["episode_index", "data/chunk_index", "data/file_index"])
                      for f in sorted((ROOT / "meta/episodes").glob("chunk-*/file-*.parquet"))])
    r = meta[meta["episode_index"] == ep].iloc[0]
    f = ROOT / f"data/chunk-{int(r['data/chunk_index']):03d}/file-{int(r['data/file_index']):03d}.parquet"
    df = pd.read_parquet(f, filters=[("episode_index", "=", ep)])
    s, e = clip_range(src)
    sig = lerobot_v21_episode(ROOT, ep, s, e, df=df, state_cols=["observation.state"], action_cols=["action"])
    sig.provenance.update({"format": "lerobot_v3.0 (MolmoAct2-BimanualYAM)", "parquet": str(f)})
    return sig


def read_oxe_rlds(src: dict) -> Signals:
    """RLDS TFRecord episode (fractal / language_table / toto); every numeric ``steps/observation/*``
    feature is state and every ``steps/action*`` feature is action (per-step dims inferred)."""
    from manyworlds.bench.sources_extra.oxe import OXE, RLDS
    from manyworlds.release.tfrecord import parse_example, read_record

    cfg = RLDS[src["domain"]]
    shard, k = src["extra"]["episode_key"].rsplit("#", 1)
    path = OXE / cfg["dir"] / "0.1.0" / shard
    ex = parse_example(read_record(path, int(k)))
    T = len(ex[cfg["image"]])
    skip = ("image", "rgb", "instruction", "embedding", "depth")

    def gather(prefix):
        arrs, names, keys = [], [], []
        for key in sorted(ex):
            v = ex[key]
            if not key.startswith(prefix) or isinstance(v, list) or any(t in key for t in skip):
                continue
            if v.size == 0 or v.size % T:
                continue
            a = v.reshape(T, -1).astype(np.float64)
            arrs.append(a)
            keys.append(key)
            short = key.replace("steps/", "")
            names += [f"{short}[{i}]" for i in range(a.shape[1])] if a.shape[1] > 1 else [short]
        if not arrs:
            raise SignalsUnavailable(f"{path}#{k}: no numeric {prefix}* features")
        return np.concatenate(arrs, 1), names, keys
    st, sn, sk = gather("steps/observation/")
    ac, an, ak = gather("steps/action")
    s, e = clip_range(src)
    return Signals(_window(st, s, e, "state"), _window(ac, s, e, "action"), sn, an, "recorded",
                   {"format": "rlds tfrecord", "shard": str(path), "record": int(k), "state_keys": sk,
                    "action_keys": ak, "rows": [s, e]})


def read_robotwin(src: dict) -> Signals:
    """RoboTwin 2.0 re-collection (``raw_frames`` = our recorder's w4_frames.npz): joint state of both
    arms incl. gripper; action = next joint state (RoboTwin's ``joint_action`` convention)."""
    raw = Path(src["extra"].get("raw_frames", ""))
    if not raw.is_file():
        raise SignalsUnavailable(f"missing raw_frames {raw}")
    z = np.load(raw)
    q = z["joint_action"].astype(np.float64)
    s, e = clip_range(src)
    q = _window(q, s, e, "joint_action")
    names = [f"joint_state[{i}]" for i in range(q.shape[1])]
    return Signals(q, next_state(q), names, [f"next_{n}" for n in names], "next_state",
                   {"format": "robotwin w4_frames.npz", "file": str(raw), "rows": [s, e],
                    "layout": "get_left_arm_jointState() + get_right_arm_jointState() (arm joints + gripper per arm)"})


def read_robomimic_hdf5(src: dict) -> Signals:
    """robomimic-style HDF5 demo (LIBERO, RoboCasa HDF5): ``data/<demo>/actions`` + every low-dim
    ``obs/*`` dataset (images skipped)."""
    import h5py

    ex = src["extra"]
    s, e = clip_range(src)
    with h5py.File(ex["hdf5"], "r") as h:
        g = h["data"][ex["demo"]]
        obs = g["obs"]
        keys = sorted(k for k in obs if obs[k].ndim <= 2 and "image" not in k and "rgb" not in k and "depth" not in k)
        st, sn, su = _h5_concat(obs, keys, s, e)
        ac, an, _ = _h5_concat(g, ["actions"], s, e)
    return Signals(st, ac, sn, an, "recorded", {"format": "robomimic hdf5", "file": ex["hdf5"], "demo": ex["demo"],
                                                "obs_keys": su, "rows": [s, e]})


READERS: dict[str, Callable[[dict], Signals]] = {
    "robocasa": read_robocasa,
    "droid": read_droid,
    "robocoin": read_lerobot21, "galaxea": read_lerobot21, "realsource": read_lerobot21, "dexora": read_lerobot21,
    "agibot": read_agibot,
    "robomind2": read_robomind2,
    "rh20t": read_rh20t,
    "table30": read_table30,
    "oxe_bridge": read_oxe_bridge,
    "yam": read_yam,
    "oxe_fractal": read_oxe_rlds, "oxe_language_table": read_oxe_rlds, "oxe_toto": read_oxe_rlds,
    "robotwin": read_robotwin,
    "libero": read_robomimic_hdf5,
}


def read_signals(src: dict) -> Signals:
    dom = src["domain"]
    reader = READERS.get(dom)
    if reader is None and (src.get("extra") or {}).get("hdf5") and src["extra"].get("demo"):
        reader = read_robomimic_hdf5
    if reader is None and (src.get("extra") or {}).get("raw_frames"):
        reader = read_robotwin
    if reader is None:
        raise SignalsUnavailable(f"no action reader for domain {dom!r}")
    try:
        sig = reader(src)
    except SignalsUnavailable:
        raise
    except (OSError, KeyError, IndexError, ValueError) as err:
        raise SignalsUnavailable(f"{dom}: {type(err).__name__}: {err}") from err
    T = int(src["num_frames"])
    if len(sig.state) != T or len(sig.action) != T:
        raise SignalsUnavailable(f"{dom}: {len(sig.state)} state / {len(sig.action)} action rows for {T} frames")
    if not (np.isfinite(sig.action).all()):
        sig.provenance["nonfinite_action_values"] = int((~np.isfinite(sig.action)).sum())
    sig.provenance.setdefault("domain", dom)
    return sig


def load_source(source_id: str, sources_root: Path) -> dict:
    return json.loads((sources_root / source_id / "source.json").read_text())
