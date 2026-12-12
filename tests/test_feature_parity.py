"""Feature parity tests: live RPC aggregation + build_live_features must match historical build_features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from chainfee.features.build import build_features, prepare_blocks
from chainfee.live.aggregate import aggregate_block_receipts, build_live_features
from chainfee.live.rpc import int_to_hex


def test_live_vs_historical_feature_parity():
    rng = np.random.default_rng(123)
    live_rows = []
    start_ts = 1_796_000_000

    for i in range(65):
        bn = 26_000_000 + i
        base_fee = int(rng.integers(50_000_000, 5_000_000_000))
        gas_limit = 30_000_000
        gas_used = int(rng.integers(5_000_000, gas_limit))

        # Include an empty block and a zero-tip-only block to test missing-value parity
        if i == 15:
            tips = []
        elif i == 25:
            tips = [0, 0, 0]
        else:
            tips = [0] + [int(x) for x in rng.lognormal(np.log(1e7), 0.8, size=40)]

        txs = [f"0x{bn:060x}{j:04x}" for j in range(len(tips))]
        block = {
            "number": int_to_hex(bn),
            "timestamp": int_to_hex(start_ts + i * 12),
            "baseFeePerGas": int_to_hex(base_fee),
            "gasUsed": int_to_hex(gas_used),
            "gasLimit": int_to_hex(gas_limit),
            "transactions": txs,
        }
        receipts = [
            {"transactionHash": h, "effectiveGasPrice": int_to_hex(base_fee + t), "gasUsed": int_to_hex(21_000)}
            for h, t in zip(txs, tips)
        ]
        live_rows.append(aggregate_block_receipts(block, receipts))

    live_df = pd.DataFrame(live_rows)
    live_df["block_timestamp"] = pd.to_datetime(live_df["block_timestamp"], utc=True)

    # Historical pipeline on the exact same per-block frame
    hist_feats = build_features(prepare_blocks(live_df))
    live_feats = build_live_features(live_df, expected_columns=list(hist_feats.columns))

    assert list(live_feats.columns) == list(hist_feats.columns)
    assert len(live_feats.columns) == 89
    assert all(str(d) == "float32" for d in live_feats.dtypes)

    a = hist_feats.to_numpy()
    b = live_feats.to_numpy()
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.allclose(np.nan_to_num(a), np.nan_to_num(b), rtol=0, atol=0)

    # Verify empty block (i=15) and zero-tip block (i=25) keep NaN thresholds (never filled with 0)
    assert pd.isna(live_df.loc[15, "p10_tip_wei"])
    assert pd.isna(live_df.loc[25, "p10_tip_wei"])
    assert live_df.loc[25, "zero_tip_transaction_share"] == 1.0
