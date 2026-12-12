"""Modular stablecoin gas-consumption extraction (USDT & USDC ERC-20 vs native ETH).

ETH, USDT, and USDC on Ethereum share the exact same EIP-1559 priority-fee market.
What differs across assets is the gas consumed by a transfer, not the tip per gas needed for inclusion:

    estimated_transaction_cost_wei = estimated_gas_used * (base_fee_wei + recommended_tip_wei)

Contract addresses are verified against official issuer documentation (see chainfee.chains.ETHEREUM_ASSETS)
and matched in lower-case; token symbols alone are never used.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from chainfee.chains import ETHEREUM_ASSETS
from chainfee.config import DATA_DIR, SQL_DIR
from chainfee.data.bq import DATASET_ID, SafeBigQuery
from chainfee.data.extract import inspect_live, latest_indexed, rel, write_json_atomic, write_parquet_atomic
from chainfee.data.sql import render_token_transfers

log = logging.getLogger("chainfee.tokens")

GAS_STATS_PATH = DATA_DIR / "processed" / "ethereum_asset_gas_stats.parquet"
GAS_SUMMARY_PATH = DATA_DIR / "manifests" / "ethereum_asset_gas_summary.json"

# Conservative fallback gas estimates used ONLY when on-chain gas stats have not been extracted yet.
# Standard ETH EOA transfer is protocol-defined at 21,000 gas; ERC-20 transfers vary by contract and
# storage slot state (warm vs cold recipient balance).
DEFAULT_GAS_ESTIMATES: dict[str, dict] = {
    "ETH": {"p50_gas_used": 21_000, "p90_gas_used": 21_000, "source": "protocol_constant"},
    "USDT": {"p50_gas_used": 63_209, "p90_gas_used": 65_000, "source": "fallback_typical_erc20"},
    "USDC": {"p50_gas_used": 65_625, "p90_gas_used": 70_000, "source": "fallback_typical_erc20"},
}


def load_asset_gas_estimates() -> dict[str, dict]:
    if GAS_SUMMARY_PATH.exists():
        data = json.loads(GAS_SUMMARY_PATH.read_text())
        if "assets" in data:
            return data["assets"]
    return DEFAULT_GAS_ESTIMATES


def estimate_transaction_cost_wei(asset: str, base_fee_wei: int, tip_wei: int, gas_used: int | None = None) -> dict:
    asset = asset.upper()
    if asset not in ETHEREUM_ASSETS:
        raise ValueError(f"Unsupported Ethereum asset: {asset}")
    est = load_asset_gas_estimates().get(asset, DEFAULT_GAS_ESTIMATES[asset])
    gas = int(gas_used) if gas_used is not None else int(est["p50_gas_used"])
    total_wei = gas * (int(base_fee_wei) + int(tip_wei))
    return {
        "asset": asset,
        "contract_address": ETHEREUM_ASSETS[asset].contract_address,
        "estimated_gas_used": gas,
        "gas_estimate_source": "user_override" if gas_used is not None else est.get("source", "measured"),
        "estimated_total_cost_wei": total_wei,
        "estimated_total_cost_eth": total_wei / 1e18,
    }


def extract_token_gas_stats(days: int = 7, dry_run_only: bool = False) -> dict:
    """Dry-run and (optionally) execute a short partition-pruned window of token_transfers + receipts + transactions."""
    from google.cloud import bigquery

    bq = SafeBigQuery().connect()
    live = inspect_live(bq)
    res = live["resolved"]
    sql = render_token_transfers(res["token_transfers"], res["receipts"], res["transactions"])

    _, latest_ts = latest_indexed(bq, res["blocks"])
    end = (latest_ts.astimezone(dt.timezone.utc) - dt.timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
    start = end - dt.timedelta(days=days)
    addrs = [ETHEREUM_ASSETS["USDT"].contract_address, ETHEREUM_ASSETS["USDC"].contract_address]
    params = [
        bigquery.ScalarQueryParameter("start_ts", "TIMESTAMP", start),
        bigquery.ScalarQueryParameter("end_ts", "TIMESTAMP", end),
        bigquery.ArrayQueryParameter("token_addresses", "STRING", addrs),
    ]
    est = bq.dry_run(sql, params)
    log.info("token_transfers dry run (%d days): %.3f GiB", days, est / 1024**3)
    bq.check_budget(est, "extract_token_transfers")
    if dry_run_only:
        return {"start": start.isoformat(), "end": end.isoformat(), "dry_run_bytes": est}

    table, rec = bq.run(sql, label="extract_token_transfers", params=params,
                        sql_file=rel(SQL_DIR / "extract_token_transfers.sql"))
    write_parquet_atomic(table, GAS_STATS_PATH)
    df = table.to_pandas()
    key_to_symbol = {
        "native_eth": "ETH",
        ETHEREUM_ASSETS["USDT"].contract_address: "USDT",
        ETHEREUM_ASSETS["USDC"].contract_address: "USDC",
    }
    assets_out = {}
    for key, sym in key_to_symbol.items():
        sub = df[df["asset_key"] == key]
        if not sub.empty:
            assets_out[sym] = {
                "p50_gas_used": int(round(sub["p50_gas_used"].median())),
                "p90_gas_used": int(round(sub["p90_gas_used"].median())),
                "mean_gas_used": float(sub["mean_gas_used"].mean()),
                "sample_tx_count": int(sub["tx_count"].sum()),
                "source": f"measured_bigquery_{days}d",
            }
    summary = {
        "dataset_id": DATASET_ID, "start_ts": start.isoformat(), "end_ts": end.isoformat(),
        "query": asdict(rec), "assets": assets_out,
    }
    write_json_atomic(GAS_SUMMARY_PATH, summary)
    return summary
