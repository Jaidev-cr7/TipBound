"""Render the committed SQL templates using columns resolved from the live schema."""
from __future__ import annotations

import re
from string import Template

from chainfee.config import SQL_DIR
from chainfee.data.bq import DATASET_ID
from chainfee.data.schema import ResolvedColumn


def _template(name: str) -> Template:
    return Template((SQL_DIR / name).read_text())


def split_named_statements(text: str) -> dict[str, str]:
    """Split a file with `-- @name: foo` markers into {name: sql}."""
    parts: dict[str, str] = {}
    current, buf = None, []
    for line in text.splitlines():
        m = re.match(r"--\s*@name:\s*(\w+)", line)
        if m:
            if current:
                parts[current] = "\n".join(buf).strip().rstrip(";")
            current, buf = m.group(1), []
        elif current:
            buf.append(line)
    if current:
        parts[current] = "\n".join(buf).strip().rstrip(";")
    return parts


def render_inspect(blocks: dict[str, ResolvedColumn], lookback_days: int = 120) -> dict[str, str]:
    text = _template("inspect_schema.sql").substitute(
        dataset=DATASET_ID, blk_number=blocks["number"].name, blk_ts=blocks["timestamp"].name,
        lookback_days=int(lookback_days),
    )
    return split_named_statements(text)


def render_block_features(blocks: dict[str, ResolvedColumn], receipts: dict[str, ResolvedColumn]) -> str:
    tx_count = blocks.get("tx_count")
    return _template("extract_block_features.sql").substitute(
        dataset=DATASET_ID,
        blk_number_expr=blocks["number"].as_int64("b"),
        blk_ts=blocks["timestamp"].name,
        blk_base_fee_big=blocks["base_fee"].as_bignumeric("b"),
        blk_gas_used_i64=blocks["gas_used"].as_int64("b"),
        blk_gas_limit_i64=blocks["gas_limit"].as_int64("b"),
        blk_tx_count_expr=tx_count.as_int64("b") if tx_count else "CAST(NULL AS INT64)",
        rc_number_expr=receipts["number"].as_int64("r"),
        rc_ts=receipts["timestamp"].name,
        rc_egp_big=receipts["effective_gas_price"].as_bignumeric("r"),
    )


def render_token_transfers(tt: dict[str, ResolvedColumn], receipts: dict[str, ResolvedColumn],
                           txs: dict[str, ResolvedColumn]) -> str:
    for need, src in (("tx_hash", receipts), ("to_address", receipts), ("gas_used", receipts),
                      ("input", txs), ("value", txs)):
        if need not in src:
            raise KeyError(f"token extension requires column concept '{need}'")
    return _template("extract_token_transfers.sql").substitute(
        dataset=DATASET_ID,
        tt_tx_hash=tt["tx_hash"].name, tt_token=tt["token_address"].name, tt_ts=tt["timestamp"].name,
        rc_tx_hash=receipts["tx_hash"].name, rc_ts=receipts["timestamp"].name,
        rc_to=receipts["to_address"].name, rc_gas_used_i64=receipts["gas_used"].as_int64("r"),
        tx_ts=txs["timestamp"].name, tx_hash=txs["tx_hash"].name, tx_input=txs["input"].name,
        tx_value_big=txs["value"].as_bignumeric("x"),
    )
