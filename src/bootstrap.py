"""Calendar-week circular block bootstrap stratified by horizon (Table 1 notes; Politis and Romano, 1992)."""

from __future__ import annotations

from typing import Callable

import numpy as np


def circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of one circular block bootstrap sample of length n: ceil(n/block) blocks with uniform start, wrap-around."""
    if n <= 0 or block <= 0:
        raise ValueError("n and block must be positive")
    n_blocks = -(-n // block)
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def stratified_bootstrap(groups: dict, stat: Callable[[dict], dict[str, float]], reps: int, block: int, level: float,
                         seed: int) -> dict[str, tuple[float, float]]:
    """Percentile intervals of the statistics returned by `stat`.

    `groups` maps a horizon to an array-like of per-week observations ordered by calendar week; `stat` receives the
    dict of resampled groups (each horizon resampled separately) and returns named scalars.
    """
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {}
    for _ in range(reps):
        sample = {h: x[circular_block_indices(len(x), block, rng)] for h, x in groups.items()}
        for name, val in stat(sample).items():
            draws.setdefault(name, []).append(val)
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    return {k: (float(np.percentile(v, lo)), float(np.percentile(v, hi))) for k, v in draws.items()}
