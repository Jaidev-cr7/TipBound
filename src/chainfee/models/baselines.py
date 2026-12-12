"""Leakage-safe baseline policies. All outputs at row t use only blocks <= t."""
from __future__ import annotations

import pandas as pd


def baseline_wallet(blocks: pd.DataFrame, percentile: int, window: int = 10) -> pd.Series:
    """Baseline A (eth_feeHistory-style wallet heuristic): mean over the last `window` blocks
    (inclusive of t) of each block's `percentile`-th tip percentile. Wei."""
    s = pd.to_numeric(blocks[f"p{percentile}_tip_wei"], errors="coerce").astype("float64")
    return s.rolling(window, min_periods=1).mean().rename(f"baseline_wallet_p{percentile}")


def baseline_empirical(target: pd.Series, k: int, q: float, window: int = 300) -> pd.Series:
    """Baseline B: rolling empirical q-quantile of the most recent *fully realised* targets.

    At time t, target(t', k) is known only for t' <= t - k (it depends on blocks up to t'+k).
    """
    realised = target.shift(k)
    return realised.rolling(window, min_periods=max(20, window // 10)).quantile(q).rename(f"baseline_empirical_k{k}_q{q}")
