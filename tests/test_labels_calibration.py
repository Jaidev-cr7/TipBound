import math

import numpy as np
import pandas as pd

from chainfee.calibration.conformal import fit_conformal
from chainfee.labels.targets import forward_min_target
from chainfee.models.baselines import baseline_empirical, baseline_wallet
from chainfee.models.splits import chronological_splits
from tests.conftest import make_blocks


def test_forward_min_basic():
    thr = pd.Series([5.0, 3.0, 4.0, 1.0, 6.0, 2.0])
    t1 = forward_min_target(thr, 1)
    assert list(t1[:5]) == [3.0, 4.0, 1.0, 6.0, 2.0] and math.isnan(t1.iloc[5])
    t3 = forward_min_target(thr, 3)
    assert list(t3[:3]) == [1.0, 1.0, 1.0] and t3[3:].isna().all()


def test_forward_min_missing_policy():
    thr = pd.Series([5.0, np.nan, np.nan, 2.0, 7.0, 9.0])
    t2 = forward_min_target(thr, 2)
    assert math.isnan(t2.iloc[0])          # t+1, t+2 both missing -> NaN
    assert t2.iloc[1] == 2.0               # min over observed {nan, 2}
    t1 = forward_min_target(thr, 1)
    assert math.isnan(t1.iloc[1])


def test_target_ignores_beyond_horizon():
    thr = pd.Series(np.arange(10, 0, -1, dtype=float))
    a = forward_min_target(thr, 3)
    thr2 = thr.copy(); thr2.iloc[5:] = -100.0
    b = forward_min_target(thr2, 3)
    # targets for t <= 1 only use t+1..t+3 <= 4 -> unaffected
    assert np.array_equal(a.iloc[:2].to_numpy(), b.iloc[:2].to_numpy())
    # target never includes block t itself
    thr3 = thr.copy(); thr3.iloc[0] = -1
    assert forward_min_target(thr3, 3).iloc[0] == a.iloc[0]


def test_baselines_causal():
    raw = make_blocks(n=200, seed=3)
    a = baseline_wallet(raw, 50, 10)
    pert = raw.copy(); pert.loc[pert.index > 100, "p50_tip_wei"] = 10**15
    b = baseline_wallet(pert, 50, 10)
    assert np.allclose(a.iloc[:101], b.iloc[:101], equal_nan=True)
    tgt = forward_min_target(pd.Series(np.arange(200, dtype=float)), 3)
    e1 = baseline_empirical(tgt, 3, 0.9, 50)
    tgt2 = tgt.copy(); tgt2.iloc[98:] = 1e9  # target(98,3) depends on block 101 -> known only at t >= 101
    e2 = baseline_empirical(tgt2, 3, 0.9, 50)
    np.testing.assert_array_equal(e1.iloc[:101].to_numpy(), e2.iloc[:101].to_numpy())


def test_splits_purged_and_ordered():
    s = chronological_splits(10_000, {"train": .6, "validation": .1, "calibration": .15, "test": .15}, purge=64)
    names = ["train", "validation", "calibration", "test"]
    for a, b in zip(names, names[1:]):
        assert s[b].start - s[a].end == 64
    assert s["test"].end == 10_000 and s["train"].start == 0


def test_conformal_rank_and_coverage():
    rng = np.random.default_rng(0)
    y = rng.normal(size=999); pred = np.zeros(999)
    c = fit_conformal(y, pred, 0.9)
    assert c.rank == math.ceil(1000 * 0.9) and c.n == 999
    assert c.correction == np.sort(y)[c.rank - 1]
    # empirical coverage on fresh exchangeable data close to >= 0.9
    yt = rng.normal(size=200_000)
    assert np.mean(yt <= c.apply(np.zeros_like(yt))) > 0.885


def test_conformal_infinite_when_too_few():
    c = fit_conformal(np.array([1.0, 2.0]), np.zeros(2), 0.95)
    assert c.correction == float("inf")
