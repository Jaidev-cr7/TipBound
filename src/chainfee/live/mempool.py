"""Experimental public-mempool observer (`eth_subscribe("newPendingTransactions")`).

IMPORTANT LIMITATIONS:
- A node only observes pending transactions propagated to its own local transaction pool.
- Private order flow (MEV relays, Flashbots Protect, private builder RPCs) is NOT visible.
- Historical mempool state cannot be reconstructed from confirmed blockchain tables.
- Pending transaction feeds are provider-dependent and frequently incomplete under load.
- This experimental dataset MUST NOT be mixed into historical confirmed-block labels without a
  separate modelling and evaluation design.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from chainfee.config import LIVE_DIR
from chainfee.live.rpc import EthereumRPCClient, RPCError, RPCMethodUnsupportedError, hex_to_int

log = logging.getLogger("chainfee.live.mempool")
UTC = dt.timezone.utc

MEMPOOL_DB = LIVE_DIR / "mempool_observations.db"

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS pending_transactions (
    tx_hash TEXT PRIMARY KEY,
    observed_at TEXT NOT NULL,
    sender TEXT,
    nonce INTEGER,
    max_fee_per_gas_wei INTEGER,
    max_priority_fee_per_gas_wei INTEGER,
    gas_limit INTEGER,
    included_block INTEGER,
    included_at TEXT,
    inclusion_delay_s REAL,
    replaced_by_tx_hash TEXT
);
CREATE INDEX IF NOT EXISTS idx_pending_sender_nonce ON pending_transactions(sender, nonce);
"""


class MempoolObserver:
    """Optional experimental collector for public pending transactions."""

    def __init__(self, rpc: EthereumRPCClient, db_path: Path | str = MEMPOOL_DB):
        self.rpc = rpc
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.db_path), timeout=30.0) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.executescript(_CREATE_SQL)

    def record_pending(self, tx: dict[str, Any], observed_at: dt.datetime | None = None) -> bool:
        ts = (observed_at or dt.datetime.now(UTC)).isoformat()
        tx_hash = tx.get("hash")
        if not tx_hash:
            return False
        sender = (tx.get("from") or "").lower() or None
        nonce = hex_to_int(tx.get("nonce"))
        max_fee = hex_to_int(tx.get("maxFeePerGas") or tx.get("gasPrice"))
        max_prio = hex_to_int(tx.get("maxPriorityFeePerGas"))
        gas_lim = hex_to_int(tx.get("gas"))
        with sqlite3.connect(str(self.db_path), timeout=30.0) as conn:
            # Detect same-(sender, nonce) replacement if an earlier unconfirmed tx exists
            if sender is not None and nonce is not None:
                conn.execute(
                    "UPDATE pending_transactions SET replaced_by_tx_hash = ? "
                    "WHERE sender = ? AND nonce = ? AND tx_hash != ? AND included_block IS NULL",
                    (tx_hash, sender, nonce, tx_hash),
                )
            cur = conn.execute(
                "INSERT OR IGNORE INTO pending_transactions "
                "(tx_hash, observed_at, sender, nonce, max_fee_per_gas_wei, max_priority_fee_per_gas_wei, gas_limit) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (tx_hash, ts, sender, nonce, max_fee, max_prio, gas_lim),
            )
            return cur.rowcount > 0

    def mark_included(self, block_number: int, block_timestamp: dt.datetime, tx_hashes: list[str]) -> int:
        if not tx_hashes:
            return 0
        iso = block_timestamp.astimezone(UTC).isoformat()
        updated = 0
        with sqlite3.connect(str(self.db_path), timeout=30.0) as conn:
            for h in tx_hashes:
                row = conn.execute(
                    "SELECT observed_at FROM pending_transactions WHERE tx_hash = ? AND included_block IS NULL", (h,)
                ).fetchone()
                if row:
                    obs = dt.datetime.fromisoformat(row[0])
                    delay = max(0.0, (block_timestamp.astimezone(UTC) - obs).total_seconds())
                    conn.execute(
                        "UPDATE pending_transactions SET included_block = ?, included_at = ?, inclusion_delay_s = ? "
                        "WHERE tx_hash = ?",
                        (int(block_number), iso, delay, h),
                    )
                    updated += 1
        return updated

    async def stream_pending(self, stop_event: asyncio.Event, max_events: int | None = None) -> int:
        if not self.rpc.ws_url:
            raise RPCMethodUnsupportedError("ETH_RPC_WS_URL required for newPendingTransactions subscription.")
        import websockets

        seen = 0
        async with websockets.connect(self.rpc.ws_url, open_timeout=self.rpc.timeout) as ws:
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "eth_subscribe", "params": ["newPendingTransactions"]}))
            ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=self.rpc.timeout))
            if "error" in ack and ack["error"] is not None:
                raise RPCMethodUnsupportedError(f"newPendingTransactions unsupported: {ack['error'].get('message')}")
            while not stop_event.is_set():
                if max_events is not None and seen >= max_events:
                    break
                try:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=self.rpc.timeout))
                except asyncio.TimeoutError:
                    continue
                tx_hash = (msg.get("params") or {}).get("result")
                if isinstance(tx_hash, str):
                    try:
                        tx = await self.rpc.call("eth_getTransactionByHash", [tx_hash])
                        if isinstance(tx, dict) and self.record_pending(tx):
                            seen += 1
                    except RPCError:
                        continue
        return seen
