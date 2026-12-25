#!/usr/bin/env python
"""Download every model UniRobo-Bench needs and register it in configs/model_paths.yaml.

Run on a machine with internet (training nodes have none). Gated repos
(nvidia/Cosmos-*, facebook/sam3.1, facebook/dinov3-*) need HF_TOKEN from an
account that accepted the license on the model page.

  python scripts/download_bench_models.py --list
  python scripts/download_bench_models.py                    # all TODO entries
  python scripts/download_bench_models.py --only cowtracker,dreamsim
  python scripts/download_bench_models.py --all --root /data/weights   # fresh setup
  python scripts/download_bench_models.py --print-commands   # plain hf CLI commands
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from manyworlds.bench.paths import CONFIG, _parse_simple_yaml  # noqa: E402
from manyworlds.io.hf_download import download_url, snapshot  # noqa: E402


@dataclass(frozen=True)
class Asset:
    name: str
    section: str
    kind: str  # hf | url | gdrive | manual
    target: str  # relative to --root
    repo: str = ""
    repo_type: str = "model"
    include: tuple[str, ...] = ("*",)
    exclude: tuple[str, ...] = ()
    urls: tuple[str, ...] = ()
    gated: bool = False
    size_gb: float = 0.0
    unzip: bool = False
    note: str = ""
    requires: tuple[str, ...] = field(default=())
    merge_into: str = ""  # symlink files of merge_from subdirs into one dir (from_pretrained needs one dir)
    merge_from: tuple[str, ...] = ()


ROBOCASA_TASKS = ("PnPCounterToSink", "PnPCounterToCab", "OpenSingleDoor")

ASSETS: tuple[Asset, ...] = (
    # ---- metrics ----
    Asset("cowtracker", "metrics", "hf", "facebook/cowtracker", repo="facebook/cowtracker", size_gb=3.9),
    Asset("tapnextpp", "metrics", "hf", "google/tapnet", repo="google/tapnet",
          include=("tapnextpp_*", "README.md"), size_gb=5.1),
    Asset("sam3_1", "metrics", "hf", "facebook/sam3.1", repo="facebook/sam3.1", gated=True, size_gb=7.0),
    Asset("qwen3_8_27b", "metrics", "hf", "Qwen/Qwen3.8-27B", repo="Qwen/Qwen3.8-27B", size_gb=55.6),
    Asset("dreamsim", "metrics", "url", "dreamsim", unzip=True, size_gb=1.2, urls=(
        "https://github.com/ssundaram21/dreamsim/releases/download/v0.2.0-checkpoints/dreamsim_ensemble_checkpoint.zip",
        "https://github.com/ssundaram21/dreamsim/releases/download/v0.2.0-checkpoints/dreamsim_dino_vitb16_checkpoint.zip",
    ), note="pip install dreamsim; load with dreamsim(pretrained=True, cache_dir=<path>)"),
    Asset("dinov3_vitl16", "metrics", "hf", "facebook/dinov3-vitl16-pretrain-lvd1689m",
          repo="facebook/dinov3-vitl16-pretrain-lvd1689m", gated=True, size_gb=1.2),
    Asset("vjepa2_1_vitl", "metrics", "url", "facebook/vjepa2_1_vitl_dist_vitG_384.pt", size_gb=1.3,
          urls=("https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",)),
    Asset("qwen3_5_9b", "metrics", "hf", "Qwen/Qwen3.5-9B", repo="Qwen/Qwen3.5-9B", size_gb=19.3),
    Asset("phyjudge_9b_lora", "metrics", "hf", "NU-World-Model-Embodied-AI/phyjudge-9B",
          repo="NU-World-Model-Embodied-AI/phyjudge-9B", size_gb=0.2, requires=("qwen3_5_9b",)),
    Asset("clip_vit_l14", "metrics", "hf", "openai/clip-vit-large-patch14",
          repo="openai/clip-vit-large-patch14", include=("*.json", "*.txt", "model.safetensors"), size_gb=1.7),
    Asset("effort_detector", "metrics", "gdrive", "Effort/effort_clip_L14_trainOn_sdv14.pth", size_gb=1.2,
          urls=("1UXf1hC9FC1yV93uKwXSkdtepsgpIAU9d",), requires=("clip_vit_l14",),
          note="code: github.com/YZY-stack/Effort-AIGI-Detection; Google Drive needs `pip install gdown`; "
               "on quota errors download https://drive.google.com/file/d/1UXf1hC9FC1yV93uKwXSkdtepsgpIAU9d in a browser"),
    Asset("locateanything_3b", "metrics", "hf", "nvidia/LocateAnything-3B", repo="nvidia/LocateAnything-3B", size_gb=7.7,
          note="open-vocabulary grounding (text -> boxes/points); code github.com/NVlabs/Eagle/tree/main/Embodied"),
    Asset("cotracker3", "metrics", "hf", "facebook/cotracker3", repo="facebook/cotracker3", size_gb=0.8),
    # ---- generators ----
    Asset("minimax_h3", "generators", "hf", "MiniMax-H3", repo="MiniMaxAI/MiniMax-H3", size_gb=354.0),
    Asset("wan2_1_vace_14b", "generators", "hf", "Wan-AI/Wan2.1-VACE-14B", repo="Wan-AI/Wan2.1-VACE-14B", size_gb=75.3),
    Asset("wan2_2_animate_2_14b", "generators", "hf", "Wan-AI/Wan2.2-Animate-2-14B",
          repo="Wan-AI/Wan2.2-Animate-2-14B", size_gb=82.5),
    Asset("cosmos_predict2_5_2b", "generators", "hf", "nvidia/Cosmos-Predict2.5-2B", repo="nvidia/Cosmos-Predict2.5-2B",
          include=("README.md", "tokenizer.pth", "base/post-trained/*", "robot/action-cond/*"), gated=True, size_gb=13.0,
          note="tokenizer for Transfer2.5; robot/action-cond is the same-base robot specialist"),
    Asset("cosmos_reason1_7b", "generators", "hf", "nvidia/Cosmos-Reason1-7B", repo="nvidia/Cosmos-Reason1-7B",
          size_gb=16.6, note="Transfer2.5 / Predict2.5 text encoder"),
    Asset("cosmos_transfer2_5_2b", "generators", "hf", "nvidia/Cosmos-Transfer2.5-2B", repo="nvidia/Cosmos-Transfer2.5-2B",
          include=("README.md", "general/*"), gated=True, size_gb=41.0,
          requires=("cosmos_predict2_5_2b", "cosmos_reason1_7b"),
          note="auto/multiview is the 7-camera driving model, not needed"),
    Asset("robotransfer", "generators", "hf", "HorizonRobotics/RoboTransfer", repo="HorizonRobotics/RoboTransfer", size_gb=9.0),
    Asset("cosmos_predict2_base", "generators", "hf", "nvidia/Cosmos-Predict2-2B-Video2World",
          repo="nvidia/Cosmos-Predict2-2B-Video2World",
          include=("README.md", "config.json", "model_index.json", "model-480p-10fps.pt", "tokenizer/*"),
          gated=True, size_gb=4.4, requires=("t5_11b",), note="AnchorDream base; AnchorDream loads model-480p-10fps.pt"),
    Asset("t5_11b", "generators", "hf", "nvidia/Cosmos-Predict2-2B-Video2World",
          repo="nvidia/Cosmos-Predict2-2B-Video2World", gated=True, size_gb=9.7,
          include=("text_encoder/*", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
                   "tokenizer/special_tokens_map.json", "tokenizer/spiece.model"),
          merge_into="t5_11b_encoder", merge_from=("text_encoder", "tokenizer"),
          note="T5-11B encoder shipped with Cosmos-Predict2 (AnchorDream only runs the encoder); "
               "full google-t5/t5-11b is 45 GB and not needed"),
    Asset("anchordream_robocasa", "generators", "hf", "AnchorDream-RoboCasa", repo="Jay-Ye/AnchorDream-RoboCasa",
          exclude=(".*",), size_gb=4.0, requires=("cosmos_predict2_base",)),
    # ---- datasets ----
    Asset("robocasa", "datasets", "hf", "AnchorDream-RoboCasa-HDF5",
          repo="Jay-Ye/AnchorDream-RoboCasa-HDF5", repo_type="dataset",
          include=tuple(f"datasets/v0.1/single_stage/*/{t}/*.hdf5" for t in ROBOCASA_TASKS),
          note="human + mg HDF5 of the pilot tasks; fnmatch '*' spans '/'"),
    Asset("robotransfer_real_aloha", "datasets", "hf", "_Robotics/RoboTransfer-RealData",
          repo="HorizonRobotics/RoboTransfer-RealData", repo_type="dataset", size_gb=3.3),
    Asset("robotwin2_0_unpacked", "datasets", "manual", "", repo="TianxingChen/RoboTwin2.0", repo_type="dataset",
          note="hf download TianxingChen/RoboTwin2.0 --repo-type dataset, then unzip per-embodiment archives into unpacked/"),
    Asset("droid", "datasets", "manual", "", note="1000-episode DROID subset; gsutil -m cp -r gs://gresearch/robotics/droid_100 or the RLDS release"),
    Asset("robomind2_0", "datasets", "manual", "", note="RoboMIND 2.0 official release (x-humanoid-robomind); license form required"),
    Asset("agibot_world_slice", "datasets", "manual", "", repo="agibot-world/AgiBotWorld-Beta", repo_type="dataset",
          note="gated; download a task slice with --include"),
    Asset("bridge_v2_slice", "datasets", "manual", "", note="rail-berkeley BridgeData V2 raw release, slice"),
    Asset("open_x", "datasets", "manual", "", note="Open X-Embodiment RLDS on gs://gresearch/robotics"),
    Asset("partnet_mobility", "datasets", "manual", "", repo="sapien-sim/PartNetMobility", repo_type="dataset", gated=True,
          note="gated (non-commercial); 2,347 articulated-object zips for SAPIEN; "
               "hf download sapien-sim/PartNetMobility --repo-type dataset"),
)
BY_NAME = {a.name: a for a in ASSETS}


def load_config() -> tuple[str, dict]:
    text = CONFIG.read_text()
    return text, _parse_simple_yaml(text)


def mark_ready(name: str, section: str, path: Path) -> None:
    """Set status/path of one entry in place, keeping comments and order."""
    lines = CONFIG.read_text().splitlines(keepends=True)
    sec = next(i for i, l in enumerate(lines) if l.rstrip() == f"{section}:")
    start = next((i for i in range(sec + 1, len(lines)) if re.match(rf"  {re.escape(name)}:", lines[i])), None)
    if start is None:
        insert = next((i for i in range(sec + 1, len(lines)) if lines[i].strip() and not lines[i].startswith(" ")), len(lines))
        while insert > sec + 1 and not lines[insert - 1].strip():
            insert -= 1
        a = BY_NAME[name]
        lines[insert:insert] = [f"  {name}:\n", "    status: ready\n",
                                f'    source: "{a.repo or ", ".join(a.urls)}"\n', f"    path: {path}\n"]
    else:
        i = start + 1
        while i < len(lines) and (lines[i].startswith("    ") or not lines[i].strip()):
            if lines[i].strip().startswith("status:"):
                lines[i] = "    status: ready\n"
            elif lines[i].strip().startswith("path:"):
                lines[i] = f"    path: {path}\n"
            i += 1
    CONFIG.write_text("".join(lines))


def fetch(a: Asset, root: Path, connections: int) -> Path:
    dst = root / a.target
    if a.kind == "hf":
        snapshot(a.repo, dst, repo_type=a.repo_type, include=a.include, exclude=a.exclude, connections=connections)
        if a.merge_into:
            merged = dst / a.merge_into
            merged.mkdir(exist_ok=True)
            for sub in a.merge_from:
                for f in (dst / sub).iterdir():
                    link = merged / f.name
                    if not link.exists() and f.is_file() and f.suffix != ".pth":
                        link.symlink_to(Path("..") / sub / f.name)
            return merged
    elif a.kind == "url":
        single = len(a.urls) == 1 and not a.unzip
        for u in a.urls:
            f = download_url(u, dst if single else dst / u.rsplit("/", 1)[1], connections)
            if a.unzip:
                with zipfile.ZipFile(f) as z:
                    z.extractall(dst)
    elif a.kind == "gdrive":
        if shutil.which("gdown") is None:
            raise RuntimeError("pip install gdown  (Google Drive download)")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            subprocess.run(["gdown", a.urls[0], "-O", str(dst)], check=True)
    else:
        raise RuntimeError(f"{a.name} is manual: {a.note}")
    return dst


def command(a: Asset, root: Path) -> str:
    dst = root / a.target
    if a.kind == "hf":
        inc = "".join(f" --include '{p}'" for p in a.include if a.include != ("*",))
        exc = "".join(f" --exclude '{p}'" for p in a.exclude)
        rt = " --repo-type dataset" if a.repo_type == "dataset" else ""
        return f"hf download {a.repo}{rt}{inc}{exc} --local-dir {dst}"
    if a.kind == "url":
        return "\n".join(f"wget -c {u} -P {dst if a.unzip or len(a.urls) > 1 else dst.parent}" for u in a.urls)
    if a.kind == "gdrive":
        return f"gdown {a.urls[0]} -O {dst}"
    return f"# manual: {a.note}"


def main() -> int:
    _, cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=cfg.get("root_weights", "weights"), help="weights root (default: root_weights in config)")
    p.add_argument("--data-root", default=cfg.get("root_datasets", "data"), help="datasets root (default: root_datasets)")
    p.add_argument("--only", default="", help="comma-separated asset names")
    p.add_argument("--all", action="store_true", help="include entries already marked ready")
    p.add_argument("--with-datasets", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--print-commands", action="store_true")
    p.add_argument("--no-update-config", action="store_true")
    p.add_argument("--connections", type=int, default=24)
    args = p.parse_args()
    roots = {"datasets": Path(args.data_root)}

    def root_of(a: Asset) -> Path:
        return roots.get(a.section, Path(args.root))

    def status(a: Asset) -> str:
        return cfg.get(a.section, {}).get(a.name, {}).get("status", "absent")

    if args.only:
        unknown = set(args.only.split(",")) - BY_NAME.keys()
        if unknown:
            p.error(f"unknown assets: {sorted(unknown)}")
        chosen = [BY_NAME[n] for n in args.only.split(",")]
    else:
        chosen = [a for a in ASSETS if (args.with_datasets or a.section != "datasets")
                  and (args.all or status(a) not in ("ready", "downloading"))]

    if args.list:
        for a in ASSETS:
            flags = ("gated " if a.gated else "") + a.kind
            print(f"{a.section:10s} {a.name:24s} {status(a):6s} {a.size_gb:6.1f}GB  {flags:10s} {a.repo or a.note[:60]}")
        return 0
    if args.print_commands:
        print("# export HF_TOKEN=...   # gated: " + ", ".join(a.repo for a in ASSETS if a.gated))
        for a in chosen:
            print(f"# {a.name}  ({a.size_gb:.1f} GB){'  ' + a.note if a.note and a.kind != 'manual' else ''}")
            print(command(a, root_of(a)))
        return 0

    todo = [a for a in chosen if a.kind != "manual"]
    print(f"{len(todo)} assets, ~{sum(a.size_gb for a in todo):.0f} GB -> {args.root}", flush=True)
    failed = []
    for a in todo:
        print(f"== {a.name} ({a.size_gb:.1f} GB) {a.repo or a.urls[0]}", flush=True)
        try:
            path = fetch(a, root_of(a), args.connections)
        except Exception as e:  # keep going; report at the end
            hint = " (gated: accept license on HF and export HF_TOKEN)" if a.gated and "40" in str(e) else ""
            print(f"!! {a.name} failed: {e}{hint}", flush=True)
            failed.append(a.name)
            continue
        if not args.no_update_config:
            mark_ready(a.name, a.section, path)
        print(f"ok {a.name} -> {path}", flush=True)
    for a in chosen:
        if a.kind == "manual":
            print(f"-- {a.name}: manual, {a.note}")
    if failed:
        print("failed:", ",".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
