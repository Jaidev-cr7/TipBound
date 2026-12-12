"""Evaluation metrics for proxy-threshold quantile recommendations."""
from __future__ import annotations

import numpy as np

from chainfee.models.dataset import pinball_loss

GWEI = 1e9


def evaluate_policy(rec_wei: np.ndarray, target_wei: np.ndarray, p: float, congested: np.ndarray | None = None) -> dict:
    rec_wei, target_wei = np.asarray(rec_wei, float), np.asarray(target_wei, float)
    m = np.isfinite(rec_wei) & np.isfinite(target_wei) & (rec_wei > 0) & (target_wei > 0)
    r, y = rec_wei[m], target_wei[m]
    out = {
        "n": int(m.sum()),
        "coverage": float(np.mean(r >= y)),
        "nominal": p,
        "coverage_gap": float(np.mean(r >= y) - p),
        "pinball_log": pinball_loss(np.log(y), np.log(r), p),
        "pinball_gwei": pinball_loss(y / GWEI, r / GWEI, p),
        "mean_rec_gwei": float(np.mean(r) / GWEI),
        "median_rec_gwei": float(np.median(r) / GWEI),
        "mean_target_gwei": float(np.mean(y) / GWEI),
        "matched_coverage_mean_gwei": matched_coverage_fee(r, y, p),
    }
    if congested is not None:
        c = np.asarray(congested, bool)[m]
        if c.any():
            out["congested"] = {"n": int(c.sum()), "coverage": float(np.mean(r[c] >= y[c])),
                                "mean_rec_gwei": float(np.mean(r[c]) / GWEI),
                                "pinball_log": pinball_loss(np.log(y[c]), np.log(r[c]), p)}
    return out


def matched_coverage_fee(r: np.ndarray, y: np.ndarray, p: float) -> float:
    """DIAGNOSTIC ONLY (uses test labels): mean fee after a multiplicative rescaling chosen so the
    policy's test coverage equals p exactly. Compares policies' efficiency at equal coverage."""
    ratio = np.log(y) - np.log(r)
    delta = float(np.quantile(ratio, p, method="higher"))
    return float(np.mean(r * np.exp(delta)) / GWEI)
