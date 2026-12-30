"""Which real / RoboTwin episodes may serve as evaluation sources.

W2 owns the split (``configs/bench/realism_pool.json`` -> ``reserved_for_eval``; rule implemented
in ``manyworlds.bench.realism.pool.is_reserved_for_eval``). We call W2's function directly so
both sides always agree; episode keys follow W2's ``episode_key_format``:

    droid      episode_%06d
    robomind2  <task>/<episode_dir>
    robotwin   <task>/<published_dir>/episode<N>

Newly collected RoboTwin trajectories (heterogeneous pairs, fresh seeds) are not in any pool and
are always eligible.
"""

from __future__ import annotations

from manyworlds.bench.sources.common import CONFIG_DIR, stable_hash

POOL_FILE = CONFIG_DIR / "realism_pool.json"
FALLBACK_RESERVED_PERCENT = 50

try:
    from manyworlds.bench.realism.pool import RESERVE_FRACTION
    from manyworlds.bench.realism.pool import is_reserved_for_eval as _w2_reserved
except ImportError:  # W2 module absent: deterministic stand-in, re-align when it lands
    _w2_reserved, RESERVE_FRACTION = None, None


def pool_rule(domain: str) -> str:
    if _w2_reserved is None:
        return f"fallback_sha1_mod100_lt{FALLBACK_RESERVED_PERCENT}"
    return f"W2 realism_pool reserved_for_eval (sha256 unit hash < {RESERVE_FRACTION})"


def is_reserved_for_eval(domain: str, episode_id: str) -> bool:
    """True if the episode is excluded from W2's probe-training pool and may be an eval source."""
    if _w2_reserved is None:
        return stable_hash(f"{domain}:{episode_id}") % 100 < FALLBACK_RESERVED_PERCENT
    return bool(_w2_reserved(domain, episode_id))


def pool_file_present() -> bool:
    return POOL_FILE.exists()
