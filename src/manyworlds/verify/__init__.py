"""Release-gate checks that are not part of the W1 scorer: camera view consistency and the object-edit VLM judge.

Both merge their keys into ``<root>/scores/<model>/<unit>.json`` (``metrics``), next to the W1 keys, so that
``manyworlds.release.gate`` reads every gate input from one score file. The algorithms and prompts are the ones
calibrated on the bench pilot (``outputs/bench/cache/w1/pilot/{view_check.py,vjudge/judge.py}``, 2026-10-01/02).
"""
