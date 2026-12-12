"""Causal (backward-looking) feature engineering on the block-indexed frame.

Every feature at block t is a function of blocks <= t only. Rolling windows are trailing and
inclusive of t; EWMs are causal; no centred windows, no negative shifts. See tests/test_features.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from chainfee.features.eip1559 import next_base_fee_array

TIP_PCTS = [10, 25, 50, 75, 90, 95, 99]
GWEI = 1e9


def prepare_blocks(raw: pd.DataFrame) -> pd.DataFrame:
    """Sort, de-duplicate and reindex to a contiguous block_number range.

    Blocks absent from the extract become rows with `row_missing=1` and NaN values, so that
    window arithmetic is always in *block* units and gaps are never silently bridged.
    """
    df = raw.sort_values("block_number").drop_duplicates("block_number", keep="first")
    full = pd.RangeIndex(int(df.block_number.min()), int(df.block_number.max()) + 1, name="block_number")
    df = df.set_index("block_number").reindex(full)
    df["row_missing"] = df["block_timestamp"].isna().astype(np.int8)
    df["block_timestamp"] = pd.to_datetime(df["block_timestamp"], utc=True)
    return df


def _log_gwei(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").astype("float64")
    return np.log(s.where(s > 0) / GWEI)


def build_features(blocks: pd.DataFrame, windows=(1, 3, 10, 50)) -> pd.DataFrame:
    """blocks: output of prepare_blocks (indexed by contiguous block_number)."""
    b = blocks
    f = pd.DataFrame(index=b.index)

    base = pd.to_numeric(b["base_fee_per_gas_wei"], errors="coerce").astype("float64")
    f["log_base_fee"] = np.log(base / GWEI)
    nb = next_base_fee_array(b["base_fee_per_gas_wei"].to_numpy(dtype=object),
                             b["gas_used"].to_numpy(dtype=object),
                             b["gas_limit"].to_numpy(dtype=object))
    next_base = pd.Series([float(x) if x is not None else np.nan for x in nb], index=b.index)
    f["log_next_base_fee"] = np.log(next_base / GWEI)
    f["next_base_fee_change"] = next_base / base - 1.0

    for p in TIP_PCTS:
        f[f"log_p{p}_tip"] = _log_gwei(b[f"p{p}_tip_wei"])
    f["log_min_pos_tip"] = _log_gwei(b["min_positive_tip_wei"])
    f["log_mean_pos_tip"] = _log_gwei(b["mean_positive_tip_wei"])
    f["fullness"] = pd.to_numeric(b["block_fullness"], errors="coerce")
    f["tx_count"] = pd.to_numeric(b["transaction_count"], errors="coerce").where(b["row_missing"] == 0)
    f["nonzero_tip_count"] = pd.to_numeric(b["nonzero_tip_transaction_count"], errors="coerce")
    f["zero_tip_share"] = pd.to_numeric(b["zero_tip_transaction_share"], errors="coerce")
    f["gas_limit_m"] = pd.to_numeric(b["gas_limit"], errors="coerce") / 1e6
    f["threshold_missing"] = b["p10_tip_wei"].isna().astype(np.float32)
    f["row_missing"] = b["row_missing"].astype(np.float32)

    rolled = ["log_p10_tip", "log_p25_tip", "log_p50_tip", "log_p90_tip", "log_base_fee",
              "fullness", "tx_count", "zero_tip_share", "nonzero_tip_count", "threshold_missing"]
    for w in windows:
        if w == 1:
            continue
        for c in rolled:
            r = f[c].rolling(w, min_periods=1)
            f[f"{c}_mean{w}"] = r.mean()
            if c in ("log_p10_tip", "log_p25_tip", "log_base_fee", "fullness"):
                f[f"{c}_std{w}"] = r.std()
            if c in ("log_p10_tip", "log_p25_tip"):
                f[f"{c}_min{w}"] = r.min()
                f[f"{c}_max{w}"] = r.max()
    for hl in (5, 20):  # short half-lives: a 256-block history reproduces them to < 1e-3 relative
        f[f"log_p10_tip_ewm{hl}"] = f["log_p10_tip"].ewm(halflife=hl, ignore_na=True).mean()
        f[f"fullness_ewm{hl}"] = f["fullness"].ewm(halflife=hl, ignore_na=True).mean()

    # base-fee trend (past only): log change over last k blocks
    for k in (1, 3, 10, 50):
        f[f"base_fee_trend{k}"] = f["log_base_fee"] - f["log_base_fee"].shift(k)
    f["above_target_share10"] = (f["fullness"] > 0.5).astype(float).where(f["fullness"].notna()).rolling(10, min_periods=1).mean()

    ts = b["block_timestamp"]
    secs = (ts - ts.shift(1)).dt.total_seconds()
    f["block_interval_s"] = secs
    f["block_interval_mean10"] = secs.rolling(10, min_periods=1).mean()
    hour = ts.dt.hour + ts.dt.minute / 60.0
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    f["hour_utc"] = ts.dt.hour.astype("float64")
    f["dow"] = ts.dt.day_of_week.astype("float64")
    f["is_weekend"] = (ts.dt.day_of_week >= 5).astype("float64").where(ts.notna())
    return f.astype("float32")


def feature_columns(f: pd.DataFrame) -> list[str]:
    return list(f.columns)
