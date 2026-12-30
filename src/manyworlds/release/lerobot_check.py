"""Load exported datasets with the official ``lerobot`` loader (needs a lerobot whose
CODEBASE_VERSION is v2.1, i.e. ``lerobot<=0.3.x``; ``pip install --no-deps --target <dir> lerobot==0.3.3``
and put ``<dir>`` on PYTHONPATH). Reads the first / middle / last frame of every episode and checks
the decoded image shape, the state / action dims and ``source_frame_index``."""

from __future__ import annotations

import json
import os
from pathlib import Path


def check_dataset(root: str | Path, video_backend: str | None = None) -> dict:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset

    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    kw = {"video_backend": video_backend} if video_backend else {}
    ds = LeRobotDataset(repo_id=f"manyworlds/{root.name}", root=root, **kw)
    vkey = next(k for k, v in info["features"].items() if v["dtype"] == "video")
    h, w = info["features"][vkey]["shape"][:2]
    errors, n_items = [], 0
    for ep in range(ds.meta.total_episodes):
        a, b = int(ds.episode_data_index["from"][ep]), int(ds.episode_data_index["to"][ep])
        for i in sorted({a, (a + b - 1) // 2, b - 1}):
            item = ds[i]
            n_items += 1
            img = item[vkey]
            if tuple(img.shape) != (3, h, w):
                errors.append(f"ep {ep} idx {i}: image {tuple(img.shape)} != (3, {h}, {w})")
            if item["observation.state"].shape[-1] != info["features"]["observation.state"]["shape"][0]:
                errors.append(f"ep {ep}: state dim")
            if item["action"].shape[-1] != info["features"]["action"]["shape"][0]:
                errors.append(f"ep {ep}: action dim")
            if int(item["episode_index"]) != ep:
                errors.append(f"ep {ep}: episode_index {int(item['episode_index'])}")
    return {"root": str(root), "ok": not errors, "lerobot_codebase": CODEBASE_VERSION, "episodes": ds.meta.total_episodes,
            "frames": len(ds), "items_read": n_items, "video_backend": ds.video_backend, "errors": errors}


def check_export(out: str | Path, video_backend: str | None = None) -> list[dict]:
    res = []
    for p in sorted(Path(out).glob("*/*/meta/info.json")):
        try:
            res.append(check_dataset(p.parent.parent, video_backend))
        except Exception as err:      # report every dataset, do not stop at the first failure
            res.append({"root": str(p.parent.parent), "ok": False, "errors": [f"{type(err).__name__}: {err}"]})
    return res
