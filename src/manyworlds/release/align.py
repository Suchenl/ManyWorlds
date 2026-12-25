"""Generated-frame -> source-frame index mapping.

Generators may emit a different number of frames than the source (H3 renders 243 frames at 24 fps
from a 600-frame source). Each generated frame i takes the action / state of source frame idx[i]:

* ``generator_frame_indices``: the adapter recorded which source frames it fed the model
  (``generation.json`` ``extra.frame_indices``); used when its length equals the generated frame count.
* ``identity``: same frame count.
* ``ratio_linspace``: ``round(linspace(0, n_src - 1, n_gen))``, the same proportional nearest-frame
  rule as ``align_to_source`` in ``scripts/bench_score_preservation.py`` (which maps the other way).
"""

from __future__ import annotations

import numpy as np


def gen_to_source_index(n_gen: int, n_src: int, frame_indices=None) -> tuple[np.ndarray, str]:
    if n_gen <= 0 or n_src <= 0:
        raise ValueError(f"empty video: n_gen={n_gen} n_src={n_src}")
    if frame_indices is not None and len(frame_indices) == n_gen:
        idx = np.asarray(frame_indices, np.int64)
        if idx.min() >= 0 and idx.max() < n_src and np.all(np.diff(idx) >= 0):
            return idx, "generator_frame_indices"
    if n_gen == n_src:
        return np.arange(n_gen, dtype=np.int64), "identity"
    return np.round(np.linspace(0, n_src - 1, n_gen)).astype(np.int64), "ratio_linspace"
