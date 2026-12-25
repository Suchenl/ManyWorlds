"""Node lookup for tgpu: nodes.tsv (cluster, ip) is the only source of node addresses; tgpu takes --ip.

Reclaimed nodes drop out of nodes.tsv 15 min after their heartbeat stops, so never hard-code node numbers.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

TUNNEL = Path(os.path.expandvars("${MANYWORLDS_CLUSTER_TOOLS}"))
TGPU = str(TUNNEL / "tgpu")
NODES_TSV = Path(os.environ.get("TGPU_NODES_FILE", TUNNEL / "nodes.tsv"))


def node_ips(cluster: str | None = None) -> list[str]:
    out = []
    for line in NODES_TSV.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if line.strip() and not line.lstrip().startswith("#") and len(parts) >= 2:
            if cluster is None or parts[0].strip() == cluster:
                out.append(parts[1].strip())
    return out


def tgpu(ip: str, cmd: str, timeout: int = 90) -> str:
    env = dict(os.environ, PATH=f"{TUNNEL}:{os.environ.get('PATH', '')}")
    r = subprocess.run([TGPU, "--ip", ip, "bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout,
                       env=env, cwd=os.path.expandvars("${MANYWORLDS_HOME}"))
    return r.stdout
