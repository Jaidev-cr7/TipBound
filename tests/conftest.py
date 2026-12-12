"""Shared test fixtures. Synthetic frames here are ONLY for unit-testing code paths; they are never
used for reported metrics."""
import numpy as np
import pandas as pd
import pytest


def make_blocks(n=400, seed=0, start_block=1000):
    rng = np.random.default_rng(seed)
    bn = np.arange(start_block, start_block + n)
    ts = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(np.arange(n) * 12, unit="s")
    base = (rng.lognormal(np.log(10e9), 0.3, n)).astype(np.int64)
    gl = np.full(n, 30_000_000)
    gu = (gl * rng.uniform(0.2, 1.0, n)).astype(np.int64)
    p = {q: (rng.lognormal(np.log(1e8 * (1 + q / 20)), 0.5, n)).astype(np.int64) for q in (10, 25, 50, 75, 90, 95, 99)}
    p = {q: np.sort(np.stack([p[x] for x in sorted(p)]), axis=0)[i] for i, q in enumerate(sorted(p))}
    df = pd.DataFrame({
        "block_number": bn, "block_timestamp": ts, "base_fee_per_gas_wei": base, "gas_used": gu, "gas_limit": gl,
        "header_transaction_count": 150, "transaction_count": 150, "missing_receipt_count": 0,
        "block_fullness": gu / gl, "zero_tip_transaction_share": rng.uniform(0, 0.1, n),
        "zero_tip_count": 5, "nonzero_tip_transaction_count": 145, "negative_tip_count": 0,
        "missing_effective_gas_price_count": 0, "tip_int64_overflow_count": 0,
        "min_positive_tip_wei": p[10] // 2, "max_tip_wei": p[99] * 2, "mean_positive_tip_wei": p[50],
        **{f"p{q}_tip_wei": p[q] for q in p},
    })
    for c in df.columns:
        if c.endswith("_wei") or c in ("gas_used", "gas_limit"):
            df[c] = df[c].astype("Int64")
    # some empty blocks without thresholds
    for c in [f"p{q}_tip_wei" for q in p] + ["min_positive_tip_wei", "mean_positive_tip_wei"]:
        df.loc[df.index[::37], c] = pd.NA
    return df


@pytest.fixture
def blocks():
    return make_blocks()
