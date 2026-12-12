"""Inclusion-threshold proxy labels.

threshold(t) = per-block `threshold_percentile`-th percentile of POSITIVE tips in block t
               (p10 by default, p25 evaluated as an alternative).
target(t, k) = min(threshold(t+1), ..., threshold(t+k))

Missing-threshold policy (consistent, no future forward-fill):
  * the min is taken over the OBSERVED thresholds in t+1..t+k (blocks that are empty, contain only
    zero-tip transactions, or are absent from the extract contribute no constraint);
  * if fewer than `min_observed` thresholds are observed, or the window extends past the last
    extracted block, target(t, k) is NaN and the row is excluded from training/evaluation.

LIMITATION: this is a proxy from confirmed transactions only. It does not observe the mempool,
private order flow, or builder policies; it is not ground truth for inclusion of pending transactions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def threshold_series(blocks: pd.DataFrame, percentile: int = 10) -> pd.Series:
    s = pd.to_numeric(blocks[f"p{percentile}_tip_wei"], errors="coerce").astype("float64")
    return s.where(s > 0)


def forward_min_target(threshold: pd.Series, k: int, min_observed: int = 1) -> pd.Series:
    """target(t,k) = min over threshold[t+1 .. t+k]; NaN per the policy above."""
    vals = threshold.to_numpy(dtype="float64")
    n = len(vals)
    fut = pd.Series(np.append(vals[1:], np.nan))  # fut[t] = threshold[t+1]
    rev = fut[::-1]
    mins = rev.rolling(k, min_periods=1).min()[::-1].to_numpy()
    cnt = rev.notna().astype(float).rolling(k, min_periods=1).sum()[::-1].to_numpy()
    out = np.where(cnt >= min_observed, mins, np.nan)
    out[max(n - k, 0):] = np.nan  # window not fully inside the extract
    return pd.Series(out, index=threshold.index, name=f"target_k{k}")


def realised_target_available_at(target: pd.Series, k: int) -> pd.Series:
    """Value of target(t-k, k) aligned at t: the most recent target fully observable at time t."""
    return target.shift(k)
