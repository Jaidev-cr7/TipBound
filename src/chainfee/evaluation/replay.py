"""Historical replay simulator over the proxy inclusion threshold.

For each historical submission point t (a block in the replay window):
  1. every policy produces a tip recommendation using information available at block t only
     (causal features / baselines; verified by `strict_truncation_check`);
  2. the recommendation "succeeds" iff tip >= target(t, k) = min observed threshold in t+1..t+k;
  3. we aggregate success rate, mean recommended tip, an estimated total fee for a reference gas
     amount (next base fee + tip), and performance in the most congested periods.

PROXY, NOT CONFIRMATION: success here means the tip would have cleared the p-th percentile of
positive tips observed in at least one of the next k confirmed blocks. Confirmed-block data cannot
reveal the mempool, private order flow or builder policy, so this is not a measurement of real
inclusion of a pending transaction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

GWEI = 1e9


@dataclass
class ReplayResult:
    per_policy: pd.DataFrame
    per_point: pd.DataFrame


def run_replay(block_numbers: np.ndarray, target_wei: np.ndarray, next_base_fee_wei: np.ndarray,
               recommendations: dict[str, np.ndarray], congested: np.ndarray, reference_gas: int = 21_000,
               nominal: float | None = None) -> ReplayResult:
    rows, pts = [], {"block_number": block_numbers, "target_gwei": target_wei / GWEI, "congested": congested}
    valid_t = np.isfinite(target_wei) & np.isfinite(next_base_fee_wei)
    for name, rec in recommendations.items():
        rec = np.asarray(rec, float)
        v = valid_t & np.isfinite(rec)
        ok = rec[v] >= target_wei[v]
        cost_eth = reference_gas * (next_base_fee_wei[v] + rec[v]) / 1e18
        c = congested[v]
        rows.append({
            "policy": name, "submissions": int(v.sum()), "proxy_success_rate": float(ok.mean()),
            "nominal": nominal, "mean_tip_gwei": float(rec[v].mean() / GWEI),
            "median_tip_gwei": float(np.median(rec[v]) / GWEI),
            "mean_total_fee_eth_ref_gas": float(cost_eth.mean()),
            "congested_submissions": int(c.sum()),
            "congested_success_rate": float(ok[c].mean()) if c.any() else np.nan,
            "congested_mean_tip_gwei": float(rec[v][c].mean() / GWEI) if c.any() else np.nan,
        })
        pts[f"{name}_tip_gwei"] = rec / GWEI
    return ReplayResult(pd.DataFrame(rows), pd.DataFrame(pts))


def strict_truncation_check(raw: pd.DataFrame, positions: list[int],
                            predict_from_history: Callable[[pd.DataFrame], float],
                            vectorised: np.ndarray, rtol: float = 1e-5) -> list[dict]:
    """Recompute a policy's output at t from raw blocks truncated at t (no data after t exists),
    and compare with the vectorised replay value. Any mismatch indicates look-ahead leakage."""
    out = []
    for pos in positions:
        hist = raw.iloc[: pos + 1]
        v = predict_from_history(hist)
        ref = float(vectorised[pos])
        out.append({"position": int(pos), "block_number": int(raw.block_number.iloc[pos]), "truncated": v,
                    "vectorised": ref, "match": bool(np.isclose(v, ref, rtol=rtol, equal_nan=True))})
    return out
