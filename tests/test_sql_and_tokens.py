"""Unit tests for live-schema column resolution, SQL rendering, and stablecoin cost calculation."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from chainfee.data.schema import resolve
from chainfee.data.sql import render_block_features, render_inspect, render_token_transfers
from chainfee.data.token_transfers import estimate_transaction_cost_wei


def _field(name: str, field_type: str = "INTEGER", mode: str = "NULLABLE"):
    return SimpleNamespace(name=name, field_type=field_type, mode=mode)


def test_schema_resolution_and_sql_rendering():
    blocks = resolve("blocks", [
        _field("block_number", "INTEGER"),
        _field("block_timestamp", "TIMESTAMP"),
        _field("base_fee_per_gas", "INTEGER"),
        _field("gas_used", "INTEGER"),
        _field("gas_limit", "INTEGER"),
        _field("transaction_count", "INTEGER"),
    ])
    receipts = resolve("receipts", [
        _field("block_number", "INTEGER"),
        _field("block_timestamp", "TIMESTAMP"),
        _field("transaction_hash", "STRING"),
        _field("effective_gas_price", "INTEGER"),
        _field("gas_used", "INTEGER"),
        _field("to_address", "STRING"),
    ])
    txs = resolve("transactions", [
        _field("block_number", "INTEGER"),
        _field("block_timestamp", "TIMESTAMP"),
        _field("transaction_hash", "STRING"),
        _field("input", "STRING"),
        _field("value_lossless", "STRING"),
    ])
    tt = resolve("token_transfers", [
        _field("block_number", "INTEGER"),
        _field("block_timestamp", "TIMESTAMP"),
        _field("transaction_hash", "STRING"),
        _field("address", "STRING"),
        _field("from_address", "STRING"),
        _field("to_address", "STRING"),
        _field("quantity", "STRING"),
    ])

    inspect_qs = render_inspect(blocks)
    assert "latest_block" in inspect_qs and "block_timestamp" in inspect_qs["latest_block"]

    sql = render_block_features(blocks, receipts)
    assert "BIGNUMERIC" in sql
    assert "b.block_timestamp >= @start_ts" in sql
    assert "r.block_timestamp >= @start_ts" in sql
    assert "SELECT *" not in sql

    tok_sql = render_token_transfers(tt, receipts, txs)
    assert "SAFE_CAST(x.value_lossless AS BIGNUMERIC)" in tok_sql
    assert "LOWER(t.address) IN UNNEST(@token_addresses)" in tok_sql


def test_stablecoin_cost_estimation_separates_gas():
    eth = estimate_transaction_cost_wei("ETH", base_fee_wei=10_000_000_000, tip_wei=1_000_000_000)
    usdt = estimate_transaction_cost_wei("USDT", base_fee_wei=10_000_000_000, tip_wei=1_000_000_000)
    usdc = estimate_transaction_cost_wei("USDC", base_fee_wei=10_000_000_000, tip_wei=1_000_000_000)

    assert eth["estimated_gas_used"] == 21_000
    assert usdt["estimated_gas_used"] > eth["estimated_gas_used"]
    assert usdc["estimated_gas_used"] != usdt["estimated_gas_used"]
    assert usdt["contract_address"] == "0xdac17f958d2ee523a2206206994597c13d831ec7"
    assert usdc["contract_address"] == "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"
    assert eth["estimated_total_cost_wei"] == 21_000 * 11_000_000_000

    with pytest.raises(ValueError):
        estimate_transaction_cost_wei("DOGE", 10_000_000_000, 1_000_000_000)
