"""Tests for Ethereum JSON-RPC client, block collector, SQLite recovery, and mempool observer."""
from __future__ import annotations

import asyncio
import datetime as dt
import json

import httpx
import pytest

from chainfee.live.aggregate import FeatureParityError, aggregate_block_receipts
from chainfee.live.collector import LiveBlockCollector
from chainfee.live.mempool import MempoolObserver
from chainfee.live.rpc import EthereumRPCClient, RPCError, RPCMethodUnsupportedError, int_to_hex
from chainfee.live.store import LiveBlockStore


def _make_rpc_block(bn: int, base_fee: int = 10_000_000_000, tips: list[int] | None = None, ts: int = 1_796_000_000):
    tips = [1_000_000_000, 2_000_000_000, 5_000_000_000] if tips is None else tips
    txs = [f"0x{bn:060x}{i:04x}" for i in range(len(tips))]
    block = {
        "number": int_to_hex(bn),
        "timestamp": int_to_hex(ts + bn * 12),
        "baseFeePerGas": int_to_hex(base_fee),
        "gasUsed": int_to_hex(15_000_000),
        "gasLimit": int_to_hex(30_000_000),
        "transactions": txs,
    }
    receipts = [
        {"transactionHash": h, "effectiveGasPrice": int_to_hex(base_fee + t), "gasUsed": int_to_hex(21_000)}
        for h, t in zip(txs, tips)
    ]
    return block, receipts


def _mock_transport(blocks_map: dict[int, tuple[dict, list[dict]]], *, support_block_receipts: bool = True, fail_primary: bool = False):
    def handler(request: httpx.Request) -> httpx.Response:
        if fail_primary and "primary" in str(request.url):
            return httpx.Response(503, text="upstream down")
        payload = json.loads(request.content.decode())

        def handle_one(req: dict) -> dict:
            m = req["method"]
            params = req.get("params", [])
            rid = req["id"]
            if m == "eth_blockNumber":
                return {"jsonrpc": "2.0", "id": rid, "result": int_to_hex(max(blocks_map))}
            if m == "eth_getBlockByNumber":
                bn = int(params[0], 16)
                blk = blocks_map.get(bn, (None, []))[0]
                return {"jsonrpc": "2.0", "id": rid, "result": blk}
            if m == "eth_getBlockReceipts":
                if not support_block_receipts:
                    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "method not found"}}
                bn = int(params[0], 16)
                return {"jsonrpc": "2.0", "id": rid, "result": blocks_map[bn][1]}
            if m == "eth_getTransactionReceipt":
                h = params[0]
                for _, rcpts in blocks_map.values():
                    for r in rcpts:
                        if r["transactionHash"] == h:
                            return {"jsonrpc": "2.0", "id": rid, "result": r}
                return {"jsonrpc": "2.0", "id": rid, "result": None}
            if m == "eth_feeHistory":
                return {"jsonrpc": "2.0", "id": rid, "result": {"baseFeePerGas": ["0x1"], "gasUsedRatio": [0.5]}}
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unsupported {m}"}}

        if isinstance(payload, list):
            return httpx.Response(200, json=[handle_one(r) for r in payload])
        return httpx.Response(200, json=handle_one(payload))

    return httpx.MockTransport(handler)


def test_rpc_fallback_provider_and_receipt_fallback():
    blocks_map = {100: _make_rpc_block(100)}
    transport = _mock_transport(blocks_map, support_block_receipts=False, fail_primary=True)

    async def _run():
        rpc = EthereumRPCClient(
            "http://primary.local", fallback_http_url="http://fallback.local", retries=1, transport=transport
        )
        try:
            assert await rpc.get_block_number() == 100
            rcpts = await rpc.get_block_receipts(100)
            assert len(rcpts) == 3
            assert rpc._block_receipts_supported is False
            fh = await rpc.get_fee_history()
            assert "baseFeePerGas" in fh
            with pytest.raises(RPCMethodUnsupportedError):
                await rpc.call("eth_nonExistentMethod")
        finally:
            await rpc.aclose()

    asyncio.run(_run())


def test_collector_backfill_duplicates_out_of_order_and_restart_recovery(tmp_path):
    blocks_map = {bn: _make_rpc_block(bn) for bn in range(500, 560)}
    transport = _mock_transport(blocks_map, support_block_receipts=True)
    db_path = tmp_path / "live.db"

    async def _run():
        rpc = EthereumRPCClient("http://primary.local", transport=transport)
        store = LiveBlockStore(db_path)
        collector = LiveBlockCollector(rpc, store, buffer_size=100, min_ready_blocks=51)
        try:
            # Backfill 51 blocks up to 555 (missed-block recovery)
            added = await collector.catch_up(target_block=555)
            assert added == 51
            assert collector.is_buffer_ready is True
            assert collector.latest_block_number == 555

            # Duplicate block is ignored
            assert await collector.process_block_number(555) is False

            # Missed gap 556..558 recovered in order
            added_gap = await collector.catch_up(target_block=559)
            assert added_gap == 4
            assert collector.latest_block_number == 559

            # Out-of-window ancient block ignored safely
            assert await collector.process_block_number(10) is False
        finally:
            await rpc.aclose()

        # Simulate restart: new collector loads persisted buffer from SQLite
        rpc2 = EthereumRPCClient("http://primary.local", transport=transport)
        collector2 = LiveBlockCollector(rpc2, LiveBlockStore(db_path), buffer_size=100, min_ready_blocks=51)
        try:
            assert collector2.buffer_count == 55
            assert collector2.latest_block_number == 559
            assert collector2.is_buffer_ready is True
        finally:
            await rpc2.aclose()

    asyncio.run(_run())


def test_receipt_retrieval_failure_fails_closed():
    blk, rcpts = _make_rpc_block(200)
    with pytest.raises(FeatureParityError):
        aggregate_block_receipts(blk, rcpts[:-1])  # missing 1 receipt

    blk_no_bf = dict(blk)
    del blk_no_bf["baseFeePerGas"]
    with pytest.raises(FeatureParityError):
        aggregate_block_receipts(blk_no_bf, rcpts)


def test_mempool_observer_records_inclusion_and_replacement(tmp_path):
    obs = MempoolObserver(EthereumRPCClient(None), db_path=tmp_path / "mempool.db")
    t0 = dt.datetime(2026, 12, 12, 10, 0, 0, tzinfo=dt.timezone.utc)
    assert obs.record_pending({"hash": "0xaaa", "from": "0x1", "nonce": "0x5", "maxFeePerGas": "0x10"}, observed_at=t0)
    assert obs.record_pending({"hash": "0xbbb", "from": "0x1", "nonce": "0x5", "maxFeePerGas": "0x20"}, observed_at=t0)
    n_inc = obs.mark_included(26_000_000, t0 + dt.timedelta(seconds=14), ["0xbbb"])
    assert n_inc == 1
