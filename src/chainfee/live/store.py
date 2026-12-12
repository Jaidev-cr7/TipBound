"""Lightweight local SQLite persistence for rolling live Ethereum block aggregates."""
from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from chainfee.config import LIVE_BLOCKS_DB

BLOCK_COLUMNS = [
    "block_number",
    "block_timestamp",
    "base_fee_per_gas_wei",
    "gas_used",
    "gas_limit",
    "header_transaction_count",
    "transaction_count",
    "missing_receipt_count",
    "block_fullness",
    "zero_tip_transaction_share",
    "zero_tip_count",
    "nonzero_tip_transaction_count",
    "negative_tip_count",
    "missing_effective_gas_price_count",
    "tip_int64_overflow_count",
    "min_positive_tip_wei",
    "p10_tip_wei",
    "p25_tip_wei",
    "p50_tip_wei",
    "p75_tip_wei",
    "p90_tip_wei",
    "p95_tip_wei",
    "p99_tip_wei",
    "max_tip_wei",
    "mean_positive_tip_wei",
    "feature_version",
    "collected_at",
]

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS live_blocks (
    block_number INTEGER PRIMARY KEY,
    block_timestamp TEXT NOT NULL,
    base_fee_per_gas_wei INTEGER,
    gas_used INTEGER NOT NULL,
    gas_limit INTEGER NOT NULL,
    header_transaction_count INTEGER,
    transaction_count INTEGER NOT NULL,
    missing_receipt_count INTEGER,
    block_fullness REAL,
    zero_tip_transaction_share REAL,
    zero_tip_count INTEGER,
    nonzero_tip_transaction_count INTEGER,
    negative_tip_count INTEGER,
    missing_effective_gas_price_count INTEGER,
    tip_int64_overflow_count INTEGER,
    min_positive_tip_wei INTEGER,
    p10_tip_wei INTEGER,
    p25_tip_wei INTEGER,
    p50_tip_wei INTEGER,
    p75_tip_wei INTEGER,
    p90_tip_wei INTEGER,
    p95_tip_wei INTEGER,
    p99_tip_wei INTEGER,
    max_tip_wei INTEGER,
    mean_positive_tip_wei INTEGER,
    feature_version TEXT NOT NULL,
    collected_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_live_blocks_ts ON live_blocks(block_timestamp);
"""


class LiveBlockStore:
    """SQLite (WAL mode) store for recent per-block Ethereum aggregates."""

    def __init__(self, db_path: Path | str = LIVE_BLOCKS_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_CREATE_SQL)

    def insert_block(self, record: dict[str, Any]) -> bool:
        """Insert a block if not already present (duplicate-safe). Returns True if newly inserted."""
        row = dict(record)
        row.setdefault("feature_version", "v1_89f")
        row.setdefault("collected_at", dt.datetime.now(dt.timezone.utc).isoformat())
        placeholders = ",".join("?" for _ in BLOCK_COLUMNS)
        cols = ",".join(BLOCK_COLUMNS)
        values = [row.get(c) for c in BLOCK_COLUMNS]
        with self._connect() as conn:
            cur = conn.execute(f"INSERT OR IGNORE INTO live_blocks ({cols}) VALUES ({placeholders})", values)
            return cur.rowcount > 0

    def has_block(self, block_number: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("SELECT 1 FROM live_blocks WHERE block_number = ?", (int(block_number),))
            return cur.fetchone() is not None

    def latest_block_number(self) -> int | None:
        with self._connect() as conn:
            cur = conn.execute("SELECT MAX(block_number) FROM live_blocks")
            row = cur.fetchone()
            return int(row[0]) if row and row[0] is not None else None

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM live_blocks").fetchone()[0])

    def load_recent(self, limit: int = 256) -> pd.DataFrame:
        """Load the most recent `limit` blocks sorted ascending by block_number."""
        cols = ",".join(BLOCK_COLUMNS)
        with self._connect() as conn:
            df = pd.read_sql_query(
                f"SELECT {cols} FROM (SELECT {cols} FROM live_blocks ORDER BY block_number DESC LIMIT ?) ORDER BY block_number ASC",
                conn,
                params=(int(limit),),
            )
        if not df.empty:
            df["block_timestamp"] = pd.to_datetime(df["block_timestamp"], utc=True)
            for c in BLOCK_COLUMNS:
                if c.endswith("_wei") or c in ("block_number", "gas_used", "gas_limit", "transaction_count"):
                    df[c] = df[c].astype("Int64")
        return df

    def get_block(self, block_number: int) -> dict[str, Any] | None:
        cols = ",".join(BLOCK_COLUMNS)
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(f"SELECT {cols} FROM live_blocks WHERE block_number = ?", (int(block_number),)).fetchone()
            return dict(row) if row else None

    def prune(self, keep_last: int = 2000) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM live_blocks WHERE block_number NOT IN "
                "(SELECT block_number FROM live_blocks ORDER BY block_number DESC LIMIT ?)",
                (int(keep_last),),
            )
            return cur.rowcount
