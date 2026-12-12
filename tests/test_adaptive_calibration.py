"""Tests for Adaptive Conformal Inference (ACI), delayed maturation, persistence, and walk-forward causality."""
from __future__ import annotations

import math

import numpy as np
import pytest

from chainfee.calibration.adaptive import AdaptiveConformalManager, aci_step_update
from chainfee.evaluation.walkforward import run_walkforward_aci


def test_aci_update_direction_and_step_math():
    # p = 0.90 -> alpha = 0.10, eta = 0.05
    # Miss (y > q + delta): delta increases by +eta * (1 - alpha) = +0.045
    d_miss, err_m, res_m = aci_step_update(delta=0.0, observed_y=2.0, raw_pred=1.0, nominal_p=0.90, eta=0.05)
    assert err_m == 1
    assert math.isclose(res_m, 1.0)
    assert math.isclose(d_miss, 0.045)

    # Hit (y <= q + delta): delta decreases by -eta * alpha = -0.005
    d_hit, err_h, _ = aci_step_update(delta=0.0, observed_y=0.5, raw_pred=1.0, nominal_p=0.90, eta=0.05)
    assert err_h == 0
    assert math.isclose(d_hit, -0.005)


def test_aci_converges_to_nominal_coverage_under_shift():
    rng = np.random.default_rng(7)
    n = 3000
    bn = np.arange(10_000, 10_000 + n)
    raw = np.full(n, np.log(1e9))
    # Regime shift at t=1000: target jumps up by +2.0 in log space
    y_log = np.log(1e9) + rng.normal(0.0, 0.4, n) + np.where(np.arange(n) >= 1000, 2.0, 0.0)
    wf = run_walkforward_aci(bn, raw, np.exp(y_log), initial_delta=0.0, nominal_p=0.90, horizon=3, eta=0.05,
                             min_correction=None, max_correction=None)
    cov_after = float(np.mean(y_log[1200:] <= wf.pred_log[1200:]))
    assert 0.87 <= cov_after <= 0.93


def test_delayed_maturation_separate_states_and_restart_idempotency(tmp_path):
    db = tmp_path / "aci.db"
    mgr = AdaptiveConformalManager(db_path=db, step_size=0.1)

    mgr.ensure_state(threshold_percentile=10, horizon=1, nominal_probability=0.95, initial_static_correction=0.0, model_version="v1")
    mgr.ensure_state(threshold_percentile=10, horizon=3, nominal_probability=0.95, initial_static_correction=0.5, model_version="v1")
    mgr.ensure_state(threshold_percentile=10, horizon=10, nominal_probability=0.90, initial_static_correction=-0.2, model_version="v1")

    # Enqueue at block 100
    assert mgr.enqueue_prediction(threshold_percentile=10, horizon=1, nominal_probability=0.95, block_number=100,
                                  raw_pred_log=10.0, static_correction=0.0, adaptive_correction_used=0.0, model_version="v1")
    assert mgr.enqueue_prediction(threshold_percentile=10, horizon=3, nominal_probability=0.95, block_number=100,
                                  raw_pred_log=10.0, static_correction=0.5, adaptive_correction_used=0.5, model_version="v1")
    assert mgr.enqueue_prediction(threshold_percentile=10, horizon=10, nominal_probability=0.90, block_number=100,
                                  raw_pred_log=10.0, static_correction=-0.2, adaptive_correction_used=-0.2, model_version="v1")
    # Duplicate enqueue ignored
    assert mgr.enqueue_prediction(threshold_percentile=10, horizon=3, nominal_probability=0.95, block_number=100,
                                  raw_pred_log=10.0, static_correction=0.5, adaptive_correction_used=0.5, model_version="v1") is False

    thresholds = {bn: {10: math.exp(12.0)} for bn in range(101, 112)}  # always misses (12 > 10.5)

    # At block 100: nothing matures
    assert mgr.mature_predictions(100, thresholds) == []

    # At block 101: ONLY k=1 matures (k=3 and k=10 remain pending!)
    ev1 = mgr.mature_predictions(101, thresholds)
    assert len(ev1) == 1 and ev1[0]["horizon"] == 1
    assert mgr.get_state(10, 3, 0.95).matured_count == 0
    assert mgr.get_state(10, 10, 0.90).matured_count == 0

    # At block 103: k=3 matures; k=1 does NOT double-update; k=10 still pending
    ev3 = mgr.mature_predictions(103, thresholds)
    assert len(ev3) == 1 and ev3[0]["horizon"] == 3
    assert mgr.get_state(10, 1, 0.95).matured_count == 1
    assert mgr.get_state(10, 3, 0.95).matured_count == 1
    assert math.isclose(mgr.get_state(10, 3, 0.95).current_correction, 0.5 + 0.1 * 0.95)

    # Restart simulation: re-open SQLite from disk, re-run mature_predictions(103) -> 0 duplicate updates!
    mgr2 = AdaptiveConformalManager(db_path=db, step_size=0.1)
    assert mgr2.mature_predictions(103, thresholds) == []
    assert mgr2.get_state(10, 3, 0.95).matured_count == 1

    # At block 110: k=10 matures
    ev10 = mgr2.mature_predictions(110, thresholds)
    assert len(ev10) == 1 and ev10[0]["horizon"] == 10
    assert mgr2.get_state(10, 10, 0.90).matured_count == 1


def test_walkforward_no_future_label_leakage():
    """Perturbing targets at index >= t_cut must NOT change any adaptive prediction at index <= t_cut + k - 1."""
    n = 100
    bn = np.arange(1000, 1000 + n)
    raw = np.full(n, 15.0)
    tgt1 = np.full(n, math.exp(15.0))
    tgt2 = tgt1.copy()
    t_cut = 40
    k = 10
    tgt2[t_cut:] = math.exp(22.0)  # huge future spike starting at t_cut

    w1 = run_walkforward_aci(bn, raw, tgt1, initial_delta=0.0, nominal_p=0.95, horizon=k, eta=0.05)
    w2 = run_walkforward_aci(bn, raw, tgt2, initial_delta=0.0, nominal_p=0.95, horizon=k, eta=0.05)

    # Outcome at t_cut matures at block 1000 + t_cut + k (index t_cut + k), so all predictions
    # up to index t_cut + k - 1 must be bit-identical!
    np.testing.assert_array_equal(w1.pred_log[: t_cut + k], w2.pred_log[: t_cut + k])
    # At index t_cut + k, the matured spike must increase delta
    assert w2.delta_trace[t_cut + k] > w1.delta_trace[t_cut + k]
