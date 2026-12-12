"""Prequential walk-forward simulator for delayed-outcome Adaptive Conformal Inference (ACI).

Strict causality invariant:
    At block b_t, only predictions issued at earlier blocks b_s whose target horizon has completed
    (b_s + k <= b_t) are matured and allowed to update the adaptive correction delta.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class WalkForwardResult:
    pred_log: np.ndarray
    delta_trace: np.ndarray
    matured_count: int
    clip_count: int


def run_walkforward_aci(
    block_numbers: np.ndarray,
    raw_pred_log: np.ndarray,
    target_wei: np.ndarray,
    *,
    initial_delta: float,
    nominal_p: float,
    horizon: int,
    eta: float,
    min_correction: float | None = -6.0,
    max_correction: float | None = 6.0,
) -> WalkForwardResult:
    """Run delayed-outcome one-sided ACI sequentially over chronological block predictions."""
    bn = np.asarray(block_numbers, dtype=np.int64)
    raw = np.asarray(raw_pred_log, dtype=np.float64)
    tgt = np.asarray(target_wei, dtype=np.float64)
    n = len(bn)

    pred_log = np.empty(n, dtype=np.float64)
    delta_trace = np.empty(n, dtype=np.float64)

    alpha = 1.0 - float(nominal_p)
    delta = float(initial_delta)
    # Min-heap of (maturity_block, issue_index, issued_pred_log, target_log)
    pending: list[tuple[int, int, float, float]] = []
    matured = 0
    clips = 0

    for i in range(n):
        cur_bn = int(bn[i])
        # 1. Mature all pending predictions whose k-block horizon has completed by cur_bn
        while pending and pending[0][0] <= cur_bn:
            _, _, issued_pred, y_log = heapq.heappop(pending)
            miscov = 1.0 if y_log > issued_pred else 0.0
            delta_new = delta + eta * (miscov - alpha)
            if min_correction is not None and delta_new < min_correction:
                delta_new = float(min_correction)
                clips += 1
            elif max_correction is not None and delta_new > max_correction:
                delta_new = float(max_correction)
                clips += 1
            delta = delta_new
            matured += 1

        # 2. Issue prediction at cur_bn using ONLY matured updates
        delta_trace[i] = delta
        p_i = raw[i] + delta
        pred_log[i] = p_i

        # 3. Enqueue outcome to mature at cur_bn + horizon
        if math.isfinite(tgt[i]) and tgt[i] > 0.0 and math.isfinite(p_i):
            heapq.heappush(pending, (cur_bn + int(horizon), i, p_i, math.log(tgt[i])))

    return WalkForwardResult(pred_log=pred_log, delta_trace=delta_trace, matured_count=matured, clip_count=clips)


def rolling_coverage_series(rec_wei: np.ndarray, target_wei: np.ndarray, window: int = 1000) -> np.ndarray:
    """Trailing rolling empirical coverage over valid entries."""
    rec = np.asarray(rec_wei, dtype=np.float64)
    tgt = np.asarray(target_wei, dtype=np.float64)
    valid = np.isfinite(rec) & np.isfinite(tgt) & (rec > 0) & (tgt > 0)
    hits = np.where(valid, (rec >= tgt).astype(np.float64), np.nan)
    n = len(hits)
    out = np.full(n, np.nan, dtype=np.float64)
    csum = np.nancumsum(np.where(valid, hits, 0.0))
    ccnt = np.cumsum(valid.astype(np.int64))
    for i in range(n):
        lo = i - window
        s = csum[i] - (csum[lo] if lo >= 0 else 0.0)
        c = ccnt[i] - (ccnt[lo] if lo >= 0 else 0)
        if c >= max(50, window // 10):
            out[i] = s / c
    return out
