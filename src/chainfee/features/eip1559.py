"""Deterministic EIP-1559 base-fee update (integer Wei arithmetic, no ML).

Reference: EIP-1559 (London). For parent block P:
    gas_target = P.gas_limit // ELASTICITY_MULTIPLIER
    if P.gas_used == gas_target: next = P.base_fee
    if P.gas_used >  gas_target: delta = max(P.base_fee * (gas_used - target) // target // 8, 1); next = base + delta
    if P.gas_used <  gas_target: delta = P.base_fee * (target - gas_used) // target // 8;          next = base - delta
"""
from __future__ import annotations

import numpy as np

ELASTICITY_MULTIPLIER = 2
BASE_FEE_MAX_CHANGE_DENOMINATOR = 8


def next_base_fee(base_fee: int, gas_used: int, gas_limit: int) -> int:
    base_fee, gas_used, gas_limit = int(base_fee), int(gas_used), int(gas_limit)
    target = gas_limit // ELASTICITY_MULTIPLIER
    if target <= 0:
        raise ValueError("gas_limit must be >= 2")
    if gas_used == target:
        return base_fee
    if gas_used > target:
        delta = base_fee * (gas_used - target) // target // BASE_FEE_MAX_CHANGE_DENOMINATOR
        return base_fee + max(delta, 1)
    delta = base_fee * (target - gas_used) // target // BASE_FEE_MAX_CHANGE_DENOMINATOR
    return base_fee - delta


def next_base_fee_array(base_fee, gas_used, gas_limit) -> np.ndarray:
    """Vectorised over arrays using Python ints (object dtype) to avoid int64 overflow. NA -> None."""
    import pandas as pd

    out = np.empty(len(base_fee), dtype=object)
    for i, (b, u, l) in enumerate(zip(base_fee, gas_used, gas_limit)):
        if pd.isna(b) or pd.isna(u) or pd.isna(l):
            out[i] = None
        else:
            out[i] = next_base_fee(int(b), int(u), int(l))
    return out


def max_base_fee_after(next_base: int, horizon: int) -> int:
    """Upper bound on the base fee of any block within `horizon` blocks after submission.

    The first eligible block has base fee `next_base`; with ELASTICITY_MULTIPLIER = 2 a completely
    full parent (gas_used == gas_limit == 2*target) gives the maximum increase max(base // 8, 1),
    so iterating that update k-1 times is an exact upper bound.
    """
    b = int(next_base)
    for _ in range(max(horizon - 1, 0)):
        b = b + max(b // BASE_FEE_MAX_CHANGE_DENOMINATOR, 1)
    return b
