"""Resolve actual column names from the live BigQuery schema (never hard-assume names)."""
from __future__ import annotations

from dataclasses import dataclass

# concept -> ordered candidate column names (first match in the live schema wins)
CANDIDATES: dict[str, dict[str, list[str]]] = {
    "blocks": {
        "number": ["block_number", "number"],
        "timestamp": ["block_timestamp", "timestamp"],
        "base_fee": ["base_fee_per_gas", "base_fee_per_gas_lossless"],
        "gas_used": ["gas_used", "gas_used_lossless"],
        "gas_limit": ["gas_limit", "gas_limit_lossless"],
        "tx_count": ["transaction_count"],
        "hash": ["block_hash", "hash"],
    },
    "receipts": {
        "number": ["block_number"],
        "timestamp": ["block_timestamp"],
        "tx_hash": ["transaction_hash", "hash"],
        "effective_gas_price": ["effective_gas_price", "effective_gas_price_lossless"],
        "gas_used": ["gas_used", "gas_used_lossless"],
        "to_address": ["to_address"],
        "block_hash": ["block_hash"],
    },
    "transactions": {
        "number": ["block_number"],
        "timestamp": ["block_timestamp"],
        "tx_hash": ["transaction_hash", "hash"],
        "to_address": ["to_address"],
        "input": ["input"],
        "value": ["value", "value_lossless"],
    },
    "token_transfers": {
        "number": ["block_number"],
        "timestamp": ["block_timestamp"],
        "tx_hash": ["transaction_hash"],
        "token_address": ["address", "token_address", "contract_address"],
        "from": ["from_address"],
        "to": ["to_address"],
        "value": ["quantity", "value", "value_lossless"],
        "event_type": ["event_type"],
    },
}

REQUIRED = {
    "blocks": ["number", "timestamp", "base_fee", "gas_used", "gas_limit"],
    "receipts": ["number", "timestamp", "effective_gas_price"],
    "transactions": ["number", "timestamp", "tx_hash"],
    "token_transfers": ["number", "timestamp", "tx_hash", "token_address", "from", "to", "value"],
}


@dataclass
class ResolvedColumn:
    name: str
    field_type: str  # BigQuery standard type, e.g. INTEGER, STRING, BIGNUMERIC

    def as_bignumeric(self, alias: str) -> str:
        ref = f"{alias}.{self.name}"
        t = self.field_type.upper()
        if t in ("STRING",):
            return f"SAFE_CAST({ref} AS BIGNUMERIC)"
        if t in ("INTEGER", "INT64", "NUMERIC", "BIGNUMERIC", "BIGDECIMAL"):
            return f"CAST({ref} AS BIGNUMERIC)"
        raise TypeError(f"Column {ref} of type {t} cannot be used as an integer amount")

    def as_int64(self, alias: str) -> str:
        ref = f"{alias}.{self.name}"
        t = self.field_type.upper()
        if t in ("INTEGER", "INT64"):
            return ref
        return f"SAFE_CAST({ref} AS INT64)"


def resolve(table: str, schema_fields: list) -> dict[str, ResolvedColumn]:
    """schema_fields: list of google.cloud.bigquery.SchemaField (top-level)."""
    by_name = {f.name: f for f in schema_fields}
    out: dict[str, ResolvedColumn] = {}
    for concept, cands in CANDIDATES[table].items():
        for c in cands:
            if c in by_name and by_name[c].mode != "REPEATED":
                out[concept] = ResolvedColumn(c, by_name[c].field_type)
                break
    missing = [c for c in REQUIRED[table] if c not in out]
    if missing:
        raise KeyError(f"Table {table}: could not resolve required concepts {missing}; "
                       f"available columns: {sorted(by_name)}")
    return out
