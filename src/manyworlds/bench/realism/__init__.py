"""W2 realism metrics: canonical preprocessing, p_real probe, p_auth detector, JEDi, PhyJudge.

Per-video metric keys written into ScoreRecord.metrics: ``p_real``, ``p_auth``, ``phyjudge_<axis>``.
Set-level JEDi goes to ``outputs/bench/realism_sets/<model>.json``.
"""

METRIC_KEYS = ("p_real", "p_auth")
PHYJUDGE_PREFIX = "phyjudge_"
