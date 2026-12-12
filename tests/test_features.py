import numpy as np
import pandas as pd

from chainfee.features.build import build_features, prepare_blocks
from tests.conftest import make_blocks


def test_prepare_reindexes_gaps(blocks):
    raw = blocks.drop(index=[10, 11, 12])
    b = prepare_blocks(raw)
    assert len(b) == len(blocks)
    assert b["row_missing"].sum() == 3
    assert b.index.is_monotonic_increasing


def test_features_do_not_use_future_blocks():
    """Perturb all blocks after t; features at <= t must be bit-identical."""
    raw = make_blocks(n=300, seed=1)
    full = build_features(prepare_blocks(raw))
    rng = np.random.default_rng(5)
    for t_pos in (60, 150, 299):
        pert = raw.copy()
        fut = pert.index > t_pos
        for c in pert.columns:
            if c.endswith("_wei") or c in ("gas_used",):
                pert.loc[fut, c] = (pert.loc[fut, c].astype("float64") * rng.uniform(2, 5, fut.sum())).round().astype("Int64")
        pert.loc[fut, "block_fullness"] = 0.99
        pert.loc[fut, "block_timestamp"] = pert.loc[fut, "block_timestamp"] + pd.Timedelta(hours=3)
        f2 = build_features(prepare_blocks(pert))
        a = full.iloc[: t_pos + 1].to_numpy()
        b = f2.iloc[: t_pos + 1].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b))
        assert np.allclose(np.nan_to_num(a), np.nan_to_num(b), rtol=0, atol=0)


def test_truncation_equivalence():
    """Features at t computed on data truncated at t equal features computed on the full history."""
    raw = make_blocks(n=250, seed=2)
    full = build_features(prepare_blocks(raw))
    for t_pos in (70, 200):
        trunc = build_features(prepare_blocks(raw.iloc[: t_pos + 1]))
        np.testing.assert_array_equal(trunc.iloc[-1].to_numpy(), full.iloc[t_pos].to_numpy())


def test_feature_dtype_and_hour(blocks):
    f = build_features(prepare_blocks(blocks))
    assert all(str(d) == "float32" for d in f.dtypes)
    assert f["hour_utc"].between(0, 23).all()
