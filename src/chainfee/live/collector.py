"""Background Ethereum live block collector with reconnect, backfill, and feature-buffer recovery."""
from __future__ import annotations

import asyncio
import datetime as dt
import logging
from typing import Any, Callable

import pandas as pd

from chainfee.live.aggregate import FeatureParityError, aggregate_block_receipts, build_live_features
from chainfee.live.rpc import EthereumRPCClient, RPCError, RPCMethodUnsupportedError, hex_to_int
from chainfee.live.store import LiveBlockStore

log = logging.getLogger("chainfee.live.collector")
UTC = dt.timezone.utc


class LiveBlockCollector:
    """Collects newly mined Ethereum blocks, computes exact training features, and persists to SQLite."""

    def __init__(
        self,
        rpc: EthereumRPCClient,
        store: LiveBlockStore,
        *,
        buffer_size: int = 256,
        min_ready_blocks: int = 51,
        stale_after_seconds: int = 90,
        poll_interval_seconds: float = 6.0,
        feature_version: str = "v1_89f",
        expected_features: list[str] | None = None,
        windows: tuple[int, ...] = (1, 3, 10, 50),
        on_block_collected: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.rpc = rpc
        self.store = store
        self.buffer_size = int(buffer_size)
        self.min_ready_blocks = int(min_ready_blocks)
        self.stale_after_seconds = int(stale_after_seconds)
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.feature_version = feature_version
        self.expected_features = expected_features
        self.windows = windows
        self.on_block_collected = on_block_collected

        self._buffer_df: pd.DataFrame = pd.DataFrame()
        self._latest_features: dict[str, float] | None = None
        self._latest_block_row: dict[str, Any] | None = None

        self.rpc_connected: bool = False
        self.transport_mode: str = "idle"  # "websocket" | "http_poll" | "idle"
        self.last_collected_at: dt.datetime | None = None
        self.consecutive_errors: int = 0
        self.last_error: str | None = None
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task | None = None

        self.recover_from_store()

    def recover_from_store(self) -> int:
        """Reload recent persisted blocks into the in-memory rolling buffer after restart."""
        df = self.store.load_recent(limit=self.buffer_size)
        self._buffer_df = df
        if not df.empty:
            self._recompute_latest_features()
            last_row = df.iloc[-1].to_dict()
            self._latest_block_row = last_row
            if pd.notna(last_row.get("collected_at")):
                try:
                    self.last_collected_at = dt.datetime.fromisoformat(str(last_row["collected_at"]))
                except ValueError:
                    pass
        return len(df)

    def _recompute_latest_features(self) -> None:
        if self._buffer_df.empty:
            self._latest_features = None
            return
        feats = build_live_features(
            self._buffer_df,
            expected_columns=self.expected_features,
            windows=self.windows,
        )
        last = feats.iloc[-1]
        self._latest_features = {c: float(last[c]) for c in feats.columns}

    @property
    def latest_block_number(self) -> int | None:
        if self._buffer_df.empty:
            return None
        return int(self._buffer_df["block_number"].iloc[-1])

    @property
    def buffer_count(self) -> int:
        return len(self._buffer_df)

    @property
    def is_buffer_ready(self) -> bool:
        return self.buffer_count >= self.min_ready_blocks and self._latest_features is not None

    def freshness_seconds(self, now: dt.datetime | None = None) -> float | None:
        if self._buffer_df.empty:
            return None
        now = now or dt.datetime.now(UTC)
        ts = pd.Timestamp(self._buffer_df["block_timestamp"].iloc[-1]).to_pydatetime()
        return max(0.0, (now - ts).total_seconds())

    def is_stale(self, now: dt.datetime | None = None) -> bool:
        age = self.freshness_seconds(now=now)
        if age is None:
            return True
        return age > self.stale_after_seconds

    def latest_context(self) -> tuple[dict[str, Any], dict[str, float]] | None:
        if not self.is_buffer_ready or self._latest_block_row is None or self._latest_features is None:
            return None
        return dict(self._latest_block_row), dict(self._latest_features)

    # ---------------------------------------------------------------- block ingestion
    async def process_block_number(self, block_number: int) -> bool:
        """Fetch, validate, aggregate, persist, and buffer a single block. Returns True if newly added."""
        block_number = int(block_number)
        if self.store.has_block(block_number):
            return False

        # Out-of-order guard: if block is older than our latest buffered block, only allow it if
        # it fills an actual gap within the rolling window.
        cur_latest = self.latest_block_number
        if cur_latest is not None and block_number < cur_latest - self.buffer_size:
            log.debug("Ignoring out-of-window block %d (latest=%d)", block_number, cur_latest)
            return False

        block = await self.rpc.get_block_by_number(block_number, full_transactions=False)
        if block is None:
            raise RPCError(f"Block {block_number} not available from RPC")
        tx_hashes = [t if isinstance(t, str) else t["hash"] for t in block.get("transactions", [])]
        receipts = await self.rpc.get_block_receipts(block_number, tx_hashes=tx_hashes)

        row = aggregate_block_receipts(block, receipts, feature_version=self.feature_version)
        row["collected_at"] = dt.datetime.now(UTC).isoformat()

        inserted = self.store.insert_block(row)
        if not inserted:
            return False

        self._buffer_df = self.store.load_recent(limit=self.buffer_size)
        self._recompute_latest_features()
        self._latest_block_row = self._buffer_df.iloc[-1].to_dict()
        self.last_collected_at = dt.datetime.now(UTC)
        self.consecutive_errors = 0
        self.last_error = None

        if self.on_block_collected is not None:
            try:
                self.on_block_collected(row)
            except Exception as exc:  # never crash collector on downstream hook
                log.exception("on_block_collected hook failed for block %d: %s", block_number, exc)
        return True

    async def catch_up(self, target_block: int | None = None, max_backfill: int | None = None) -> int:
        """Backfill missing blocks up to `target_block` (or latest chain head) in ascending order."""
        head = int(target_block) if target_block is not None else await self.rpc.get_block_number()
        cap = max_backfill if max_backfill is not None else self.buffer_size
        cur_latest = self.latest_block_number
        if cur_latest is None:
            start = max(0, head - min(cap, self.min_ready_blocks) + 1)
        elif head > cur_latest:
            start = max(cur_latest + 1, head - cap + 1)
        else:
            return 0

        added = 0
        for bn in range(start, head + 1):
            if self._stop_event.is_set():
                break
            if await self.process_block_number(bn):
                added += 1
        return added

    # ---------------------------------------------------------------- background loop
    def start(self) -> asyncio.Task:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self.run_forever(), name="tipbound-live-collector")
        return self._task

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self.rpc_connected = False
        self.transport_mode = "idle"

    async def run_forever(self) -> None:
        """Maintain live block ingestion using WebSocket newHeads with automatic reconnect and HTTP polling fallback."""
        backoff = 1.0
        use_ws = bool(self.rpc.ws_url)

        while not self._stop_event.is_set():
            try:
                if use_ws:
                    self.transport_mode = "websocket"
                    await self.catch_up()
                    self.rpc_connected = True
                    backoff = 1.0
                    async for header in self.rpc.subscribe_new_heads(stop_event=self._stop_event):
                        bn = hex_to_int(header.get("number"))
                        if bn is None:
                            continue
                        cur = self.latest_block_number
                        if cur is not None and bn > cur + 1:
                            log.warning("Missed blocks detected (%d -> %d); backfilling gap", cur, bn)
                            await self.catch_up(target_block=bn)
                        elif cur is None or bn > cur:
                            await self.process_block_number(bn)
                else:
                    self.transport_mode = "http_poll"
                    await self.catch_up()
                    self.rpc_connected = True
                    backoff = 1.0
                    await asyncio.sleep(self.poll_interval_seconds)
            except RPCMethodUnsupportedError as exc:
                log.warning("WebSocket subscription unsupported (%s); falling back to HTTP polling", exc)
                use_ws = False
                self.last_error = str(exc)
            except (RPCError, FeatureParityError, OSError, asyncio.TimeoutError) as exc:
                self.rpc_connected = False
                self.consecutive_errors += 1
                self.last_error = str(exc)
                log.warning("Collector error (attempt %d): %s; retrying in %.1fs",
                            self.consecutive_errors, exc, backoff)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2.0, 60.0)
            except asyncio.CancelledError:
                break

    # ---------------------------------------------------------------- status & metrics
    def status(self, active_mode: str) -> dict[str, Any]:
        age = self.freshness_seconds()
        return {
            "rpc_connected": self.rpc_connected,
            "transport_mode": self.transport_mode,
            "latest_block": self.latest_block_number,
            "last_collected_at": self.last_collected_at.isoformat() if self.last_collected_at else None,
            "buffer_size": self.buffer_count,
            "buffer_capacity": self.buffer_size,
            "min_ready_blocks": self.min_ready_blocks,
            "buffer_ready": self.is_buffer_ready,
            "data_freshness_seconds": round(age, 1) if age is not None else None,
            "stale": self.is_stale(),
            "stale_after_seconds": self.stale_after_seconds,
            "active_inference_source": active_mode,
            "consecutive_errors": self.consecutive_errors,
            "last_error": self.last_error,
        }

    def latest_metrics(self) -> dict[str, Any] | None:
        if self._latest_block_row is None:
            return None
        r = self._latest_block_row
        gwei = 1e9
        def _g(key: str) -> float | None:
            v = r.get(key)
            return round(float(v) / gwei, 6) if v is not None and not pd.isna(v) else None

        return {
            "block_number": int(r["block_number"]),
            "block_timestamp": str(r["block_timestamp"]),
            "collected_at": str(r.get("collected_at") or ""),
            "current_base_fee_gwei": _g("base_fee_per_gas_wei"),
            "gas_used": int(r["gas_used"]),
            "gas_limit": int(r["gas_limit"]),
            "block_fullness": round(float(r["block_fullness"]), 4) if pd.notna(r.get("block_fullness")) else None,
            "transaction_count": int(r["transaction_count"]),
            "zero_tip_share": round(float(r["zero_tip_transaction_share"]), 4)
            if pd.notna(r.get("zero_tip_transaction_share"))
            else None,
            "recent_tips_gwei": {
                "p10": _g("p10_tip_wei"),
                "p25": _g("p25_tip_wei"),
                "p50": _g("p50_tip_wei"),
                "p75": _g("p75_tip_wei"),
                "p90": _g("p90_tip_wei"),
                "p95": _g("p95_tip_wei"),
            },
        }
