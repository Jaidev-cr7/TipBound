"""One-sided split-conformal calibration of an upper quantile prediction.

Given a fitted predictor q̂(x) of the p-quantile of Y (here Y = log target tip), and an independent
calibration set {(x_i, y_i)}_{i=1..n}, define nonconformity scores

    s_i = y_i - q̂(x_i)

and the correction

    c = s_(r),   r = ceil((n + 1) * p)      (r-th smallest score; c = +inf if r > n).

The calibrated prediction is q̃(x) = q̂(x) + c. If calibration and test points are exchangeable,
P(Y_test <= q̃(X_test)) >= p (finite-sample marginal guarantee; Vovk et al.; Romano et al. 2019
use the analogous two-sided score for CQR). This is a one-sided split-conformal correction of a
single quantile regressor, NOT two-sided CQR.

ASSUMPTION CAVEAT: blockchain fee series are autocorrelated and non-stationary, so exchangeability
is violated; the guarantee is therefore approximate. Empirical test coverage is reported separately.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class ConformalCorrection:
    nominal: float
    n: int
    rank: int
    correction: float  # additive, in model space (log Wei for tips)
    score_quantiles: dict[str, float]

    def apply(self, pred: np.ndarray) -> np.ndarray:
        return np.asarray(pred) + self.correction

    def to_dict(self) -> dict:
        return asdict(self)


def fit_conformal(y_cal: np.ndarray, pred_cal: np.ndarray, p: float) -> ConformalCorrection:
    y_cal, pred_cal = np.asarray(y_cal, float), np.asarray(pred_cal, float)
    mask = np.isfinite(y_cal) & np.isfinite(pred_cal)
    scores = np.sort(y_cal[mask] - pred_cal[mask])
    n = len(scores)
    if n == 0:
        raise ValueError("empty calibration set")
    r = math.ceil((n + 1) * p)
    corr = float("inf") if r > n else float(scores[r - 1])
    qs = {f"q{int(round(a * 100)):02d}": float(np.quantile(scores, a)) for a in (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)}
    qs["mean"] = float(scores.mean())
    return ConformalCorrection(nominal=p, n=n, rank=r, correction=corr, score_quantiles=qs)
