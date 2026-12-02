"""Collision-free seeds for the synthetic studies (external audit item 1, Nov 6, 2026).

Replaces the additive rule 1000*rep + 7*K + int(ir) + n_noise + int(100*delta) (+ 7,000,000 for
the nonlinear design), which gave the same seed to different cells (main grid: 480 unique seeds
for 540 cells). Evaluation-only change: the generators in cssvf/synthetic.py and the method are
untouched.

The seed depends only on the data-generating cell (generator, delta, K, IR, noise, replicate),
not on the study or on sign_flip, so studies that share a cell still share its random stream,
as before (main and sign-flip grids, ablations, baselines, contrast-vs-raw are paired by design).
Masked to 31 bits so it is valid for numpy, scikit-learn and XGBoost.
"""

from __future__ import annotations

import numpy as np

SEED_ENTROPY = 20261106
GENERATORS = {"linear": 0, "nonlinear": 1}


def cell_seed(delta: float, K: int, ir: float, n_noise: int, rep: int, generator: str = "linear") -> int:
    key = (GENERATORS[generator], int(round(100 * delta)), int(K), int(round(ir)), int(n_noise), int(rep))
    ss = np.random.SeedSequence(entropy=SEED_ENTROPY, spawn_key=key)
    return int(ss.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)
