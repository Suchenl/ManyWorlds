"""Move nv5000pro GPUs from finished light backends to H3 (full, CPU offload), else Animate-2 / VACE (W5 capped plan).

Runs on the dev host (needs tgpu --ip, nodes from nodes.tsv); every --interval seconds it reads the main driver's
_queue/driver_status_main.json. A light backend whose runs have nothing queued or in flight keeps
MIN_KEEP servers (late inputs, e.g. W9 controls, still get served) and its other nv5000pro servers
are replaced by an H3 server (endpoint file in outputs/h3_servers, picked up by the H3 driver) while
the H3 driver has backlog, otherwise by whichever of Animate-2 / VACE has the longer backlog per
endpoint (VACE only if the GPU has room for it). Qwen edit shrinks to MIN_KEEP once the base run is done (it consumes the
same capped units' edited frames). Only this project's server PIDs from the endpoint JSONs are
stopped. Stops when _queue/STOP.main exists. Actions: _queue/rebalance.log.

    python -m manyworlds.bench.models.rebalance --interval 900
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from manyworlds.bench.models.base import SERVERS_ROOT, load_models_config
from manyworlds.bench.models.nodes import node_ips as listed_ips, tgpu
from manyworlds.bench.paths import BENCH_OUT, REPO

QUEUE = BENCH_OUT / "generations" / "_queue"
NV_CLUSTER = "gpu-cluster"   # node addresses come from nodes.tsv (tgpu --ip); never hard-code node numbers
LIGHT = ("anchordream", "cosmos_predict2_base", "robotransfer")
MIN_KEEP = 1
SEC_PER_UNIT = {"wan_animate2": 47.5 * 40, "wan_vace": 44.5 * 50}   # measured on RTX PRO 5000
VACE_FREE_MB = 68_000
BASE_PORT = 18360
H3_BASE_PORT = 18390
H3_ON_NV = True        # smoke 2026-09-29: H3 full (40 steps) runs on RTX PRO 5000 with --cpu-offload


def log(msg: str) -> None:
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with open(QUEUE / "rebalance.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def node_ips() -> dict[str, str]:
    """Every address of each listed nv5000pro node -> its nodes.tsv (tgpu --ip) address."""
    out = {}
    for n in listed_ips(NV_CLUSTER):
        try:
            for ip in tgpu(n, "hostname -I").split():
                out[ip] = n
        except subprocess.TimeoutExpired:
            pass
    return out


def endpoints(backend: str, ips: dict[str, str]) -> list[dict]:
    eps = []
    for f in sorted((SERVERS_ROOT / backend).glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        ip = d["url"].split("//")[1].split(":")[0]
        if ip in ips:
            eps.append({**d, "node": ips[ip], "port": int(d["url"].rsplit(":", 1)[1]), "file": str(f)})
    return eps


def backlog(status: dict, runs_of: dict[str, list[str]], backend: str) -> tuple[int, int]:
    q = sum(status[r]["queued"] + status[r]["inflight"] for r in runs_of.get(backend, []) if r in status)
    n = max((status[r]["endpoints"] for r in runs_of.get(backend, []) if r in status), default=0)
    return q, n


def h3_backlog(runs_of: dict) -> int:
    try:
        st = json.loads((QUEUE / "driver_status_h3.json").read_text(encoding="utf-8"))["runs"]
    except (OSError, json.JSONDecodeError, KeyError):
        return 0
    return backlog(st, runs_of, "h3_http")[0]


def replace(ep: dict, status: dict, runs_of: dict, dry: bool) -> None:
    node, gpu, port, pid = ep["node"], ep["gpu"], ep["port"], ep["pid"]
    check = tgpu(node, f"ps -o args= -p {pid}")
    if f"--port {port}" not in check or "bench.models.server" not in check:
        log(f"skip {ep['backend']} {node}:{port}: pid {pid} is not our server ({check.strip()[:80]})")
        return
    if dry:
        log(f"DRY would retire {ep['backend']} {node} gpu{gpu} port{port}")
        return
    tgpu(node, f"kill -TERM {pid}; for i in $(seq 30); do kill -0 {pid} 2>/dev/null || break; sleep 2; done")
    free = tgpu(node, f"nvidia-smi -i {gpu} --query-gpu=memory.total,memory.used --format=csv,noheader,nounits")
    total, used = (int(x) for x in free.split(",")) if "," in free else (0, 1 << 30)
    if h3_backlog(runs_of) > 0 and H3_ON_NV:
        port = H3_BASE_PORT + int(gpu)
        tgpu(node, f"cd {REPO}; H3_SERVER_ARGS=--cpu-offload setsid nohup bash scripts/h3_serve.sh full {gpu} {port} "
                   f"> outputs/bench/servers/logs/nv{node}_h3_g{gpu}_p{port}.log 2>&1 < /dev/null &")
        log(f"retired {ep['backend']} {node} gpu{gpu}:{port} -> H3 full (cpu offload) :{port} "
            f"(free {total - used} MB, H3 backlog {h3_backlog(runs_of)})")
        return
    eta = {b: backlog(status, runs_of, b)[0] * SEC_PER_UNIT[b] / max(1, backlog(status, runs_of, b)[1])
           for b in ("wan_animate2", "wan_vace")}
    new = "wan_vace" if eta["wan_vace"] > eta["wan_animate2"] and total - used >= VACE_FREE_MB else "wan_animate2"
    if eta[new] <= 0:
        log(f"retired {ep['backend']} {node} gpu{gpu}; no Animate-2/VACE backlog, GPU left free")
        return
    new_port = BASE_PORT + int(gpu)
    kw = "'{\"offload\": true}'" if new == "wan_animate2" else ""
    tgpu(node, f"cd {REPO}; setsid nohup bash scripts/bench_serve_model.sh {new} {gpu} {new_port} {kw} "
               f"> outputs/bench/servers/logs/nv{node}_{new}_g{gpu}_p{new_port}.log 2>&1 < /dev/null &")
    log(f"retired {ep['backend']} {node} gpu{gpu}:{port} -> {new} :{new_port} "
        f"(free {total - used} MB, eta_h {({k: round(v / 3600, 1) for k, v in eta.items()})})")


def step(ips: dict[str, str], runs_of: dict[str, list[str]], dry: bool) -> None:
    try:
        st = json.loads((QUEUE / "driver_status_main.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if time.time() - time.mktime(time.strptime(st["t"], "%Y-%m-%d %H:%M:%S")) > 600:
        log("driver_status_main.json is stale; not rebalancing")
        return
    status = st["runs"]
    done = {b: backlog(status, runs_of, b)[0] == 0 and any(r in status for r in runs_of.get(b, [])) for b in LIGHT}
    targets = [b for b in LIGHT if done[b]]
    if done.get("cosmos_predict2_base"):
        targets.append("qwen_image_edit")
    for b in targets:
        eps = endpoints(b, ips)
        for ep in eps[MIN_KEEP:]:
            replace(ep, status, runs_of, dry)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--interval", type=float, default=900)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    cfg = load_models_config()
    runs_of: dict[str, list[str]] = {}
    for run, rc in cfg["runs"].items():
        runs_of.setdefault(rc["backend"], []).append(run)
    log(f"rebalancer start; nv nodes in nodes.tsv: {listed_ips(NV_CLUSTER)}")
    while not (QUEUE / "STOP.main").exists():
        try:
            ips = node_ips()      # nodes come and go (reclaimed nodes leave nodes.tsv after 15 min)
            step(ips, runs_of, args.dry_run)
        except Exception as exc:  # keep the loop alive; the next step retries
            log(f"step error {type(exc).__name__}: {exc}")
        if args.once:
            break
        time.sleep(args.interval)
    log("rebalancer exit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
