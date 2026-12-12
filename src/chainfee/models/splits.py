"""Chronological train / validation / calibration / test splits with purge gaps."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Split:
    name: str
    start: int  # positional, inclusive
    end: int    # positional, exclusive

    def mask(self, n: int) -> np.ndarray:
        m = np.zeros(n, dtype=bool)
        m[self.start:self.end] = True
        return m


def chronological_splits(n: int, fractions: dict[str, float], purge: int) -> dict[str, Split]:
    """Contiguous segments in time order; `purge` rows dropped at every boundary.

    With purge >= max horizon, no label in an earlier split depends on blocks inside a later split;
    with purge >= max feature window, no feature window straddles a boundary either.
    """
    order = ["train", "validation", "calibration", "test"]
    total = sum(fractions[k] for k in order)
    usable = n - purge * (len(order) - 1)
    if usable <= 0:
        raise ValueError("not enough rows for splits")
    out, pos = {}, 0
    for i, k in enumerate(order):
        size = int(usable * fractions[k] / total) if i < len(order) - 1 else n - pos
        out[k] = Split(k, pos, pos + size)
        pos += size + purge
    return out
