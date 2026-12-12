"""Feature-parity per-block aggregation and live feature vector construction.

Reproduces the exact per-block statistics produced by `sql/ethereum/extract_block_features.sql`
using complete block + transaction receipt observations (transaction-count-weighted percentiles
over strictly positive tips in exact integer Wei arithmetic), and delegates rolling/EWM/temporal
feature generation directly to `chainfee.features.build.prepare_blocks` + `build_features`.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd

from chainfee.features.build import build_features, prepare_blocks
from chainfee.live.rpc import hex_to_int

INT64_MAX = 9_223_372_036_854_775_807
PERCENTILES = (10, 25, 50, 75, 90, 95, 99)


class FeatureParityError(ValueError):
    """Raised when live RPC data cannot faithfully reproduce the training feature definitions."""


def _tx_quantile_int(sorted_pos_tips: list[int], pct: int) -> int | None:
    """Nearest-rank quantile over sorted positive integer tips, matching BigQuery APPROX_QUANTILES(..., 100)[SAFE_OFFSET(pct)]."""
    n = len(sorted_pos_tips)
    if n == 0:
        return None
    # BigQuery APPROX_QUANTILES(x, 100) returns 101 boundary elements (offsets 0..100).
    idx = min(n - 1, max(0, int(round((pct / 100.0) * (n - 1)))))
    val = sorted_pos_tips[idx]
    return val if val <= INT64_MAX else None


def aggregate_block_receipts(
    block: dict[str, Any],
    receipts: list[dict[str, Any]],
    feature_version: str = "v1_89f",
) -> dict[str, Any]:
    """Aggregate one Ethereum block + its complete list of receipts into the exact per-block training schema.

    Fails closed (`FeatureParityError`) if required EIP-1559 header fields are missing or if a
    non-empty block has incomplete receipts.
    """
    block_number = hex_to_int(block.get("number"))
    ts_sec = hex_to_int(block.get("timestamp"))
    base_fee = hex_to_int(block.get("baseFeePerGas"))
    gas_used = hex_to_int(block.get("gasUsed"))
    gas_limit = hex_to_int(block.get("gasLimit"))

    if block_number is None or ts_sec is None or gas_used is None or gas_limit is None:
        raise FeatureParityError("Block header missing required fields (number/timestamp/gasUsed/gasLimit).")
    if base_fee is None:
        raise FeatureParityError(f"Block {block_number} missing baseFeePerGas (pre-EIP-1559 or unsupported RPC).")
    if gas_limit <= 0 or gas_used < 0 or gas_used > gas_limit:
        raise FeatureParityError(f"Block {block_number} has invalid gas bounds: gas_used={gas_used}, gas_limit={gas_limit}.")

    header_txs = block.get("transactions")
    header_tx_count = len(header_txs) if isinstance(header_txs, list) else len(receipts)
    receipt_count = len(receipts)
    if header_tx_count > 0 and receipt_count != header_tx_count:
        raise FeatureParityError(
            f"Block {block_number} receipt count ({receipt_count}) != header transaction count ({header_tx_count}). "
            "Cannot guarantee transaction-level feature parity."
        )

    missing_egp = 0
    neg_tips = 0
    zero_tips = 0
    overflow_tips = 0
    pos_tips: list[int] = []
    max_tip: int | None = None

    for r in receipts:
        egp = hex_to_int(r.get("effectiveGasPrice"))
        if egp is None:
            missing_egp += 1
            continue
        tip = egp - base_fee  # exact Python arbitrary-precision integer Wei arithmetic
        if max_tip is None or tip > max_tip:
            max_tip = tip
        if tip < 0:
            neg_tips += 1
        elif tip == 0:
            zero_tips += 1
        else:
            if tip > INT64_MAX:
                overflow_tips += 1
            pos_tips.append(tip)

    pos_tips.sort()
    nonzero_count = len(pos_tips)
    zero_share = (zero_tips / receipt_count) if receipt_count > 0 else None
    min_pos = pos_tips[0] if pos_tips and pos_tips[0] <= INT64_MAX else None
    mean_pos = int(round(sum(pos_tips) / nonzero_count)) if nonzero_count > 0 else None
    if mean_pos is not None and mean_pos > INT64_MAX:
        mean_pos = None
    max_tip_out = max_tip if (max_tip is not None and max_tip <= INT64_MAX) else None

    row: dict[str, Any] = {
        "block_number": block_number,
        "block_timestamp": dt.datetime.fromtimestamp(ts_sec, tz=dt.timezone.utc).isoformat(),
        "base_fee_per_gas_wei": base_fee if base_fee <= INT64_MAX else None,
        "gas_used": gas_used,
        "gas_limit": gas_limit,
        "header_transaction_count": header_tx_count,
        "transaction_count": receipt_count,
        "missing_receipt_count": header_tx_count - receipt_count,
        "block_fullness": gas_used / gas_limit,
        "zero_tip_transaction_share": zero_share,
        "zero_tip_count": zero_tips if receipt_count > 0 else None,
        "nonzero_tip_transaction_count": nonzero_count if receipt_count > 0 else None,
        "negative_tip_count": neg_tips if receipt_count > 0 else None,
        "missing_effective_gas_price_count": missing_egp if receipt_count > 0 else None,
        "tip_int64_overflow_count": overflow_tips if receipt_count > 0 else None,
        "min_positive_tip_wei": min_pos,
        "max_tip_wei": max_tip_out,
        "mean_positive_tip_wei": mean_pos,
        "feature_version": feature_version,
    }
    for pct in PERCENTILES:
        row[f"p{pct}_tip_wei"] = _tx_quantile_int(pos_tips, pct)
    return row


def build_live_features(
    blocks_df: pd.DataFrame,
    expected_columns: list[str] | None = None,
    windows: tuple[int, ...] = (1, 3, 10, 50),
) -> pd.DataFrame:
    """Compute the exact 89 training features on a live block DataFrame and verify parity."""
    if blocks_df.empty:
        raise FeatureParityError("Cannot build live features from an empty block buffer.")
    prepared = prepare_blocks(blocks_df)
    feats = build_features(prepared, windows=windows)
    if expected_columns is not None:
        actual = list(feats.columns)
        if actual != list(expected_columns):
            missing = [c for c in expected_columns if c not in actual]
            extra = [c for c in actual if c not in expected_columns]
            raise FeatureParityError(
                f"Live feature parity mismatch: missing={missing}, extra={extra}, order_equal={actual == list(expected_columns)}"
            )
    return feats
