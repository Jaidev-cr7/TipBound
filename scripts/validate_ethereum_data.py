#!/usr/bin/env python
"""Validate the downloaded per-block Ethereum dataset; write docs/DATA_QUALITY_REPORT.md from actual values."""
from __future__ import annotations

import datetime as dt
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from chainfee.config import ARTIFACT_DIR, DOCS_DIR, EXTRACTION_MANIFEST, PROCESSED_BLOCKS, RAW_DIR
from chainfee.data.extract import EXPECTED_COLUMNS, sha256_file
from chainfee.features.eip1559 import next_base_fee_array

PCT_COLS = [f"p{q}_tip_wei" for q in (10, 25, 50, 75, 90, 95, 99)]
INT_COLS = ["block_number", "base_fee_per_gas_wei", "gas_used", "gas_limit", "transaction_count", *PCT_COLS]


def main() -> int:
    checks: list[dict] = []

    def check(name, ok, detail, severity="error"):
        checks.append({"check": name, "status": "PASS" if ok else ("FAIL" if severity == "error" else "WARN"),
                       "detail": detail})

    if not PROCESSED_BLOCKS.exists():
        print(f"FAIL: {PROCESSED_BLOCKS} missing; run `make extract`.")
        return 1
    pf = pq.ParquetFile(PROCESSED_BLOCKS)
    schema = pf.schema_arrow
    df = pd.read_parquet(PROCESSED_BLOCKS, dtype_backend="numpy_nullable")
    n = len(df)
    check("file_readable", n > 0, f"{n:,} rows, {PROCESSED_BLOCKS.stat().st_size / 1024**2:.1f} MiB, "
          f"{pf.metadata.num_row_groups} row groups")
    man = json.loads(EXTRACTION_MANIFEST.read_text()) if EXTRACTION_MANIFEST.exists() else {}
    if man.get("processed_file"):
        check("sha256_matches_manifest", sha256_file(PROCESSED_BLOCKS) == man["processed_file"]["sha256"], "processed parquet hash")
    raw_files = sorted(RAW_DIR.glob("ethereum_blocks_*.parquet"))
    check("monthly_chunks_present", len(raw_files) > 0, ", ".join(f.name for f in raw_files))
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    check("expected_columns", not missing_cols, f"missing={missing_cols}")
    bad_types = {c: str(schema.field(c).type) for c in INT_COLS if c in df.columns and not str(schema.field(c).type).startswith("int")}
    check("integer_wei_dtypes", not bad_types, f"non-integer: {bad_types}" if bad_types else "all Wei/gas columns int64")
    check("timestamp_dtype", str(schema.field("block_timestamp").type).startswith("timestamp"), str(schema.field("block_timestamp").type))

    df = df.sort_values("block_number").reset_index(drop=True)
    dup = int(df.block_number.duplicated().sum())
    check("no_duplicate_blocks", dup == 0, f"{dup} duplicates")
    span = int(df.block_number.max() - df.block_number.min() + 1)
    gaps = span - df.block_number.nunique()
    check("no_block_gaps", gaps == 0, f"{gaps} missing block numbers in [{df.block_number.min()}, {df.block_number.max()}]")
    ts = pd.to_datetime(df.block_timestamp, utc=True)
    nonmono = int((ts.diff().dt.total_seconds() <= 0).sum())
    check("timestamps_strictly_increasing", nonmono == 0, f"{nonmono} non-increasing steps")
    intervals = ts.diff().dt.total_seconds().dropna()
    over_gas = int((df.gas_used > df.gas_limit).sum()); neg_gas = int((df.gas_used < 0).sum())
    check("gas_used_within_limit", over_gas == 0 and neg_gas == 0, f"gas_used>gas_limit: {over_gas}; negative: {neg_gas}")
    full_bad = int(((df.block_fullness < 0) | (df.block_fullness > 1)).sum())
    check("fullness_in_0_1", full_bad == 0, f"{full_bad} out of range")
    bf_null = int(df.base_fee_per_gas_wei.isna().sum()); bf_nonpos = int((df.base_fee_per_gas_wei <= 0).sum())
    check("base_fee_valid", bf_null == 0 and bf_nonpos == 0, f"null={bf_null}, <=0={bf_nonpos}")
    neg_tip_blocks = int((df.negative_tip_count > 0).sum()); neg_tips = int(df.negative_tip_count.fillna(0).sum())
    check("no_negative_tips", neg_tips == 0, f"{neg_tips} negative tips in {neg_tip_blocks} blocks", "warn")
    overflow = int(df.tip_int64_overflow_count.fillna(0).sum())
    check("no_tip_int64_overflow", overflow == 0, f"{overflow} tips > int64 max", "warn")
    miss_egp = int(df.missing_effective_gas_price_count.fillna(0).sum())
    check("effective_gas_price_present", miss_egp == 0, f"{miss_egp} receipts without effective_gas_price", "warn")
    mr = df.missing_receipt_count
    mr_blocks = int((mr != 0).sum())
    check("receipts_match_header_tx_count", mr_blocks <= 0.001 * n,
          f"{mr_blocks} blocks where header transaction_count != receipt count (sum diff {int(mr.sum())})")
    p = df[PCT_COLS].astype("Float64")
    mono_bad = int(sum(((p[a] > p[b]) & p[a].notna() & p[b].notna()).sum() for a, b in zip(PCT_COLS, PCT_COLS[1:])))
    check("tip_percentiles_monotone", mono_bad == 0, f"{mono_bad} violations")
    p10_null = float(df.p10_tip_wei.isna().mean())
    check("threshold_null_share_low", p10_null < 0.02, f"p10 threshold null share {p10_null:.4%}", "warn")
    empty = int((df.transaction_count == 0).sum())

    # EIP-1559 check: computed next base fee vs the actual next block's base fee
    consecutive = (df.block_number.diff().shift(-1) == 1).fillna(False).to_numpy(dtype=bool)
    calc = next_base_fee_array(df.base_fee_per_gas_wei.to_numpy(dtype=object), df.gas_used.to_numpy(dtype=object),
                               df.gas_limit.to_numpy(dtype=object))
    actual_next = df.base_fee_per_gas_wei.shift(-1).to_numpy(dtype=object)
    comp = [(c, a) for c, a, ok in zip(calc, actual_next, consecutive) if ok and c is not None and not pd.isna(a)]
    mism = [i for i, (c, a) in enumerate(comp) if int(c) != int(a)]
    mism_idx = [int(df.block_number.iloc[np.flatnonzero(consecutive)[i]]) for i in mism[:20]]
    check("eip1559_next_base_fee_exact", len(mism) == 0,
          f"{len(comp) - len(mism):,}/{len(comp):,} exact matches; mismatching parent blocks (first 20): {mism_idx}")

    def gw(s):
        s = pd.to_numeric(s, errors="coerce").astype("float64") / 1e9
        return s.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).to_dict()

    summary = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "rows": n, "block_min": int(df.block_number.min()), "block_max": int(df.block_number.max()),
        "ts_min": str(ts.min()), "ts_max": str(ts.max()),
        "empty_blocks": empty, "p10_threshold_null_share": p10_null,
        "block_interval_s": intervals.describe(percentiles=[.5, .99]).to_dict(),
        "missed_slot_intervals_gt12s": int((intervals > 12).sum()),
        "transaction_count": df.transaction_count.astype("float64").describe(percentiles=[.05, .5, .95]).to_dict(),
        "block_fullness": df.block_fullness.astype("float64").describe(percentiles=[.05, .5, .95]).to_dict(),
        "zero_tip_share": df.zero_tip_transaction_share.astype("float64").describe(percentiles=[.5, .95]).to_dict(),
        "base_fee_gwei": gw(df.base_fee_per_gas_wei),
        "tip_percentiles_gwei": {c: gw(df[c]) for c in PCT_COLS},
        "null_counts": {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()},
        "checks": checks,
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "data_quality.json").write_text(json.dumps(summary, indent=2, default=str))
    write_report(summary, man)
    for c in checks:
        print(f"[{c['status']}] {c['check']}: {c['detail']}")
    fails = [c for c in checks if c["status"] == "FAIL"]
    print(f"\n{n:,} blocks [{summary['block_min']}..{summary['block_max']}] {summary['ts_min']} -> {summary['ts_max']}")
    print(f"{len(fails)} FAIL, {sum(c['status'] == 'WARN' for c in checks)} WARN. Report: docs/DATA_QUALITY_REPORT.md")
    return 1 if fails else 0


def _fmt(d: dict, keys=("min", "1%", "5%", "25%", "50%", "75%", "95%", "99%", "max", "mean")) -> str:
    return " | ".join(f"{d[k]:.4g}" if k in d and d[k] == d[k] else "–" for k in keys)


def write_report(s: dict, man: dict) -> None:
    L = ["# Data quality report — Ethereum per-block fee dataset", "",
         f"Generated by `scripts/validate_ethereum_data.py` at {s['generated_at']} from "
         f"`data/processed/ethereum_block_features.parquet` (actual downloaded data).", "",
         f"- Rows (blocks): **{s['rows']:,}**; block range {s['block_min']:,} – {s['block_max']:,}",
         f"- Timestamp range: {s['ts_min']} → {s['ts_max']}",
         f"- Extraction window (manifest): {man.get('extraction_start_ts')} → {man.get('extraction_end_ts')} (half-open, UTC)",
         f"- Empty blocks (0 transactions): {s['empty_blocks']:,}",
         f"- Blocks without a p10 threshold (no positive tips): {s['p10_threshold_null_share']:.4%}",
         f"- Block intervals > 12 s (missed slots): {s['missed_slot_intervals_gt12s']:,}", "",
         "## Checks", "", "| Check | Status | Detail |", "|---|---|---|"]
    L += [f"| {c['check']} | {c['status']} | {c['detail']} |" for c in s["checks"]]
    L += ["", "## Distributions", "",
          "| Series | min | 1% | 5% | 25% | 50% | 75% | 95% | 99% | max | mean |", "|---|" + "---|" * 10,
          f"| base fee (gwei) | {_fmt(s['base_fee_gwei'])} |"]
    L += [f"| {c.replace('_wei', '')} (gwei) | {_fmt(v)} |" for c, v in s["tip_percentiles_gwei"].items()]
    L += [f"| transaction_count | {_fmt(s['transaction_count'])} |",
          f"| block_fullness | {_fmt(s['block_fullness'])} |",
          f"| zero_tip_share | {_fmt(s['zero_tip_share'])} |", "",
          "## Null counts", "", "| Column | Nulls |", "|---|---|"]
    L += [f"| {c} | {v:,} |" for c, v in s["null_counts"].items()]
    L += ["", "## Handling in the modelling pipeline", "",
          "- Blocks with no positive-tip transactions keep a row with NULL percentiles; they contribute no "
          "constraint to forward-min targets and appear as NaN in features (LightGBM handles NaN natively). "
          "They are never filled with zero.",
          "- Any absent block numbers are reindexed as `row_missing=1` rows so windows are measured in blocks.",
          "- Percentiles are BigQuery APPROX_QUANTILES over positive tips (approximate per-block quantiles).", ""]
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "DATA_QUALITY_REPORT.md").write_text("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
