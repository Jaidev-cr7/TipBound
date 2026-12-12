"""Monthly, resumable, budget-guarded extraction of per-block Ethereum fee aggregates."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from chainfee.config import (EXTRACTION_MANIFEST, PROCESSED_BLOCKS, RAW_DIR, REPO_ROOT, SQL_DIR,
                             load_pipeline_config)
from chainfee.data.bq import DATASET_ID, SafeBigQuery
from chainfee.data.schema import resolve
from chainfee.data.sql import render_block_features, render_inspect

log = logging.getLogger("chainfee.extract")
UTC = dt.timezone.utc

EXPECTED_COLUMNS = [
    "block_number", "block_timestamp", "base_fee_per_gas_wei", "gas_used", "gas_limit",
    "header_transaction_count", "transaction_count", "missing_receipt_count", "block_fullness",
    "zero_tip_transaction_share", "zero_tip_count", "nonzero_tip_transaction_count",
    "negative_tip_count", "missing_effective_gas_price_count", "tip_int64_overflow_count",
    "min_positive_tip_wei", "p10_tip_wei", "p25_tip_wei", "p50_tip_wei", "p75_tip_wei",
    "p90_tip_wei", "p95_tip_wei", "p99_tip_wei", "max_tip_wei", "mean_positive_tip_wei",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(REPO_ROOT))


def compute_range(latest_ts: dt.datetime, months: int, cutoff_minutes: int) -> tuple[dt.datetime, dt.datetime]:
    """end = (latest - cutoff) truncated to the hour; start = end - N calendar months (UTC, half-open)."""
    end = (latest_ts.astimezone(UTC) - dt.timedelta(minutes=cutoff_minutes)).replace(minute=0, second=0, microsecond=0)
    start = (pd.Timestamp(end) - pd.DateOffset(months=months)).to_pydatetime()
    return start, end


def month_chunks(start: dt.datetime, end: dt.datetime) -> list[tuple[dt.datetime, dt.datetime]]:
    chunks, cur = [], start
    while cur < end:
        nxt_month = (cur.replace(day=1, hour=0, minute=0, second=0, microsecond=0) + pd.DateOffset(months=1)).to_pydatetime()
        nxt = min(nxt_month, end)
        chunks.append((cur, nxt))
        cur = nxt
    return chunks


def load_manifest() -> dict:
    if EXTRACTION_MANIFEST.exists():
        return json.loads(EXTRACTION_MANIFEST.read_text())
    return {}


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def validate_chunk_table(table: pa.Table, start: dt.datetime, end: dt.datetime) -> None:
    missing = [c for c in EXPECTED_COLUMNS if c not in table.column_names]
    if missing:
        raise ValueError(f"chunk missing columns {missing}")
    df = table.select(["block_number", "block_timestamp"]).to_pandas()
    if df.empty:
        raise ValueError("chunk returned zero rows")
    if df["block_number"].duplicated().any():
        raise ValueError("duplicate block_number in chunk")
    ts = pd.to_datetime(df["block_timestamp"], utc=True)
    if ts.min() < pd.Timestamp(start) or ts.max() >= pd.Timestamp(end):
        raise ValueError("chunk timestamps outside requested half-open interval")


def write_parquet_atomic(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    back = pq.read_table(tmp)
    if back.num_rows != table.num_rows:
        raise IOError(f"read-back row mismatch for {tmp}")
    os.replace(tmp, path)


def inspect_live(bq: SafeBigQuery) -> dict:
    tables = {t: bq.client.get_table(f"{DATASET_ID}.{t}") for t in ("blocks", "receipts", "transactions", "token_transfers")}
    resolved = {t: resolve(t, tbl.schema) for t, tbl in tables.items()}
    return {"tables": tables, "resolved": resolved}


def latest_indexed(bq: SafeBigQuery, blocks_cols) -> tuple[int, dt.datetime]:
    for days in (120, 400, 1500):
        sql = render_inspect(blocks_cols, lookback_days=days)["latest_block"]
        tbl, _ = bq.run(sql, label=f"latest_block_{days}d", sql_file=rel(SQL_DIR / "inspect_schema.sql"))
        row = tbl.to_pylist()[0]
        if row["max_block_timestamp"] is not None:
            return int(row["max_block_number"]), row["max_block_timestamp"]
    raise RuntimeError("Could not find any indexed blocks")


def run_extraction(months: int | None = None, dry_run_only: bool = False, end_override: str | None = None) -> dict:
    from google.cloud import bigquery

    cfg = load_pipeline_config()
    bq = SafeBigQuery().connect()
    months = months or bq.settings.data_months
    live = inspect_live(bq)
    res = live["resolved"]
    sql = render_block_features(res["blocks"], res["receipts"])
    sql_hash = sha256_text(sql)

    latest_block, latest_ts = latest_indexed(bq, res["blocks"])
    log.info("Latest indexed block %d at %s", latest_block, latest_ts)
    if end_override:
        end = pd.Timestamp(end_override, tz="UTC").to_pydatetime()
        start = (pd.Timestamp(end) - pd.DateOffset(months=months)).to_pydatetime()
    else:
        start, end = compute_range(latest_ts, months, cfg["extraction"]["safety_cutoff_minutes"])
    chunks = month_chunks(start, end)
    log.info("Extraction range [%s, %s) in %d monthly chunks", start.isoformat(), end.isoformat(), len(chunks))

    # Dry-run every chunk first and enforce budget on the *total* before executing anything.
    prior = load_manifest()
    prior_chunks = {c["file"]: c for c in prior.get("chunks", [])}
    plan = []
    for cs, ce in chunks:
        params = [bigquery.ScalarQueryParameter("start_ts", "TIMESTAMP", cs),
                  bigquery.ScalarQueryParameter("end_ts", "TIMESTAMP", ce)]
        path = RAW_DIR / f"ethereum_blocks_{cs:%Y_%m}.parquet"
        key = {"start_ts": cs.isoformat(), "end_ts": ce.isoformat(), "sql_sha256": sql_hash,
               "schema_version": cfg["schema_version"]}
        old = prior_chunks.get(rel(path))
        reusable = bool(old and path.exists() and old.get("status") == "complete"
                        and all(old.get(k) == v for k, v in key.items())
                        and sha256_file(path) == old.get("sha256"))
        est = 0 if reusable else bq.dry_run(sql, params)
        plan.append({"start": cs, "end": ce, "params": params, "path": path, "key": key,
                     "reusable": reusable, "dry_run_bytes": est, "old": old})
        log.info("chunk %s: %s, dry-run %.3f GiB", path.name, "REUSE" if reusable else "extract", est / 1024**3)

    total_est = sum(p["dry_run_bytes"] for p in plan)
    log.info("Total dry-run estimate for pending chunks: %.3f GiB", total_est / 1024**3)
    for p in plan:
        bq.check_budget(p["dry_run_bytes"], p["path"].name)
    if total_est + bq.spent_bytes > bq.settings.total_bytes_budget:
        raise RuntimeError(f"Total estimate {total_est / 1024**3:.2f} GiB exceeds budget")
    if dry_run_only:
        return {"start": start, "end": end, "chunks": [(p["path"].name, p["dry_run_bytes"], p["reusable"]) for p in plan],
                "total_dry_run_bytes": total_est}

    manifest = {
        "dataset_id": DATASET_ID,
        "source_tables": [f"{DATASET_ID}.blocks", f"{DATASET_ID}.receipts"],
        "bigquery_location": bq.location,
        "billing_project": "<redacted: see GCP_PROJECT_ID>",
        "schema_version": cfg["schema_version"],
        "latest_indexed_block": latest_block,
        "latest_indexed_timestamp": latest_ts.isoformat(),
        "extraction_start_ts": start.isoformat(),
        "extraction_end_ts": end.isoformat(),
        "interval": "half-open [start, end), UTC",
        "safety_cutoff_minutes": cfg["extraction"]["safety_cutoff_minutes"],
        "extracted_at": dt.datetime.now(UTC).isoformat(),
        "sql_files": [rel(SQL_DIR / "extract_block_features.sql")],
        "rendered_sql_sha256": sql_hash,
        "resolved_columns": {t: {k: asdict(v) for k, v in cols.items()} for t, cols in res.items()},
        "chunks": [],
        "status": "in_progress",
    }
    write_json_atomic(EXTRACTION_MANIFEST, {**prior, "in_progress_run": manifest})

    for p in plan:
        if p["reusable"]:
            manifest["chunks"].append({**p["old"], "reused": True})
            continue
        table, rec = bq.run(sql, label=p["path"].name, params=p["params"], sql_file=manifest["sql_files"][0])
        validate_chunk_table(table, p["start"], p["end"])
        table = table.sort_by("block_number")
        write_parquet_atomic(table, p["path"])
        manifest["chunks"].append({
            "file": rel(p["path"]), **p["key"], "status": "complete", "reused": False,
            "rows": table.num_rows, "size_bytes": p["path"].stat().st_size, "sha256": sha256_file(p["path"]),
            "query": asdict(rec),
        })
        write_json_atomic(EXTRACTION_MANIFEST, {**prior, "in_progress_run": manifest})

    # Combine (bounded: monthly per-block aggregates, ~1.3M rows total).
    files = [RAW_DIR / Path(c["file"]).name for c in manifest["chunks"]]
    combined = pa.concat_tables([pq.read_table(f) for f in files], promote_options="default")
    combined = combined.sort_by("block_number")
    nums = combined.column("block_number").to_numpy()
    if len(nums) != len(set(nums.tolist())):
        raise ValueError("duplicate block_number across chunks")
    write_parquet_atomic(combined, PROCESSED_BLOCKS)

    manifest.update({
        "status": "complete",
        "records": combined.num_rows,
        "block_number_min": int(nums.min()), "block_number_max": int(nums.max()),
        "processed_file": {"file": rel(PROCESSED_BLOCKS), "size_bytes": PROCESSED_BLOCKS.stat().st_size,
                           "sha256": sha256_file(PROCESSED_BLOCKS), "rows": combined.num_rows},
        "queries": [asdict(r) for r in bq.records],
        "session_bytes_billed": bq.spent_bytes,
        "session_bytes_processed": sum(r.bytes_processed or 0 for r in bq.records),
    })
    write_json_atomic(EXTRACTION_MANIFEST, manifest)
    return manifest
