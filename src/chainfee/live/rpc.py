"""Ethereum JSON-RPC client supporting HTTP, fallback HTTP, batching, and WebSocket subscriptions.

Never hardcodes API keys or provider URLs; reads endpoints from caller / environment config.
Detects unsupported RPC methods (such as eth_getBlockReceipts on restricted nodes) and raises
RPCMethodUnsupportedError or transparently falls back to bounded batched eth_getTransactionReceipt.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, AsyncIterator

import httpx

log = logging.getLogger("chainfee.live.rpc")

_UNSUPPORTED_CODES = {-32601, -32004}


class RPCError(RuntimeError):
    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


class RPCMethodUnsupportedError(RPCError):
    """Raised when an Ethereum RPC provider does not support the requested method."""


class RPCUnavailableError(RPCError):
    """Raised when all configured RPC endpoints fail or time out."""


def hex_to_int(val: str | int | None) -> int | None:
    if val is None:
        return None
    if isinstance(val, int):
        return val
    return int(val, 16)


def int_to_hex(val: int) -> str:
    return hex(int(val))


def _is_method_unsupported(err_obj: dict[str, Any]) -> bool:
    code = err_obj.get("code")
    msg = str(err_obj.get("message", "")).lower()
    if code in _UNSUPPORTED_CODES:
        return True
    return any(
        phrase in msg
        for phrase in ("method not found", "does not exist", "not supported", "unsupported method", "not available")
    )


class EthereumRPCClient:
    """Async Ethereum JSON-RPC client with fallback HTTP endpoint, batching, and bounded concurrency."""

    def __init__(
        self,
        http_url: str | None,
        ws_url: str | None = None,
        fallback_http_url: str | None = None,
        timeout: float = 15.0,
        max_concurrency: int = 4,
        receipt_batch_size: int = 25,
        retries: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.http_urls = [u for u in (http_url, fallback_http_url) if u]
        self.ws_url = ws_url
        self.timeout = float(timeout)
        self.retries = int(retries)
        self.receipt_batch_size = max(1, int(receipt_batch_size))
        self._sem = asyncio.Semaphore(max(1, int(max_concurrency)))
        self._req_id = 0
        self._block_receipts_supported: bool | None = None
        self._client = httpx.AsyncClient(timeout=self.timeout, transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    async def _post_json(self, payload: Any) -> Any:
        if not self.http_urls:
            raise RPCUnavailableError("No ETH_RPC_HTTP_URL configured.")
        last_exc: Exception | None = None
        for url in self.http_urls:
            for attempt in range(1, self.retries + 1):
                try:
                    async with self._sem:
                        resp = await self._client.post(url, json=payload)
                    resp.raise_for_status()
                    return resp.json()
                except (httpx.HTTPError, ValueError) as exc:
                    last_exc = exc
                    if attempt < self.retries:
                        await asyncio.sleep(min(0.5 * (2 ** (attempt - 1)), 4.0))
            log.warning("RPC endpoint failed after %d attempts: %s", self.retries, last_exc)
        raise RPCUnavailableError(f"All configured RPC HTTP endpoints failed: {last_exc}") from last_exc

    async def call(self, method: str, params: list[Any] | None = None) -> Any:
        req = {"jsonrpc": "2.0", "id": self._next_id(), "method": method, "params": params or []}
        data = await self._post_json(req)
        if not isinstance(data, dict):
            raise RPCError(f"Malformed JSON-RPC response for {method}: expected object")
        if "error" in data and data["error"] is not None:
            err = data["error"]
            msg = f"RPC {method} error ({err.get('code')}): {err.get('message')}"
            if _is_method_unsupported(err):
                raise RPCMethodUnsupportedError(msg, code=err.get("code"))
            raise RPCError(msg, code=err.get("code"))
        return data.get("result")

    async def batch_call(self, calls: list[tuple[str, list[Any]]]) -> list[Any]:
        if not calls:
            return []
        reqs = [
            {"jsonrpc": "2.0", "id": self._next_id(), "method": m, "params": p}
            for m, p in calls
        ]
        id_order = [r["id"] for r in reqs]
        raw = await self._post_json(reqs)
        if not isinstance(raw, list):
            raise RPCError("Malformed JSON-RPC batch response: expected list")
        by_id = {item["id"]: item for item in raw if isinstance(item, dict) and "id" in item}
        results: list[Any] = []
        for rid in id_order:
            item = by_id.get(rid)
            if item is None:
                raise RPCError(f"Missing batch item for request id {rid}")
            if "error" in item and item["error"] is not None:
                err = item["error"]
                msg = f"RPC batch error ({err.get('code')}): {err.get('message')}"
                if _is_method_unsupported(err):
                    raise RPCMethodUnsupportedError(msg, code=err.get("code"))
                raise RPCError(msg, code=err.get("code"))
            results.append(item.get("result"))
        return results

    # ---------------------------------------------------------------- standard Ethereum methods
    async def get_block_number(self) -> int:
        res = await self.call("eth_blockNumber")
        val = hex_to_int(res)
        if val is None:
            raise RPCError("eth_blockNumber returned null")
        return val

    async def get_block_by_number(self, block_number: int | str, full_transactions: bool = False) -> dict[str, Any] | None:
        tag = block_number if isinstance(block_number, str) else int_to_hex(block_number)
        return await self.call("eth_getBlockByNumber", [tag, bool(full_transactions)])

    async def get_transaction_receipt(self, tx_hash: str) -> dict[str, Any] | None:
        return await self.call("eth_getTransactionReceipt", [tx_hash])

    async def get_block_receipts(self, block_number: int, tx_hashes: list[str] | None = None) -> list[dict[str, Any]]:
        """Fetch all transaction receipts for a block.

        Uses `eth_getBlockReceipts` when supported (1 RPC call per block), and automatically falls
        back to bounded batched `eth_getTransactionReceipt` calls when the provider does not support it.
        """
        if tx_hashes is not None and len(tx_hashes) == 0:
            return []

        if self._block_receipts_supported is not False:
            try:
                res = await self.call("eth_getBlockReceipts", [int_to_hex(block_number)])
                if isinstance(res, list):
                    self._block_receipts_supported = True
                    return res
            except RPCMethodUnsupportedError:
                log.info("eth_getBlockReceipts unsupported by provider; falling back to batched eth_getTransactionReceipt")
                self._block_receipts_supported = False

        if tx_hashes is None:
            blk = await self.get_block_by_number(block_number, full_transactions=False)
            if blk is None:
                raise RPCError(f"Block {block_number} not found")
            tx_hashes = [t if isinstance(t, str) else t["hash"] for t in blk.get("transactions", [])]

        receipts: list[dict[str, Any]] = []
        for i in range(0, len(tx_hashes), self.receipt_batch_size):
            chunk = tx_hashes[i : i + self.receipt_batch_size]
            try:
                batch_res = await self.batch_call([("eth_getTransactionReceipt", [h]) for h in chunk])
            except RPCError:
                # Some public providers disable JSON-RPC batching; fall back to bounded individual calls
                batch_res = list(await asyncio.gather(*(self.get_transaction_receipt(h) for h in chunk)))
            for tx_h, rcpt in zip(chunk, batch_res):
                if rcpt is None:
                    raise RPCError(f"Missing receipt for tx {tx_h} in block {block_number}")
                receipts.append(rcpt)
        return receipts

    async def get_fee_history(
        self, block_count: int = 10, newest_block: str = "latest", reward_percentiles: list[float] | None = None
    ) -> dict[str, Any]:
        """Diagnostic wrapper for eth_feeHistory (NOTE: reward percentiles are gas-weighted, NOT
        equivalent to TipBound's transaction-count-weighted training percentiles)."""
        params: list[Any] = [int_to_hex(block_count), newest_block]
        if reward_percentiles is not None:
            params.append(reward_percentiles)
        res = await self.call("eth_feeHistory", params)
        if not isinstance(res, dict):
            raise RPCError("eth_feeHistory returned invalid payload")
        return res

    # ---------------------------------------------------------------- WebSocket newHeads subscription
    async def subscribe_new_heads(self, stop_event: asyncio.Event | None = None) -> AsyncIterator[dict[str, Any]]:
        """Yield new block headers via eth_subscribe('newHeads'). Caller handles reconnect loop."""
        if not self.ws_url:
            raise RPCMethodUnsupportedError("No ETH_RPC_WS_URL configured for WebSocket subscriptions.")
        import websockets

        async with websockets.connect(self.ws_url, open_timeout=self.timeout, ping_interval=20, ping_timeout=20) as ws:
            sub_req = {"jsonrpc": "2.0", "id": self._next_id(), "method": "eth_subscribe", "params": ["newHeads"]}
            await ws.send(json.dumps(sub_req))
            ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=self.timeout))
            if "error" in ack and ack["error"] is not None:
                err = ack["error"]
                msg = f"eth_subscribe(newHeads) failed: {err.get('message')}"
                if _is_method_unsupported(err):
                    raise RPCMethodUnsupportedError(msg, code=err.get("code"))
                raise RPCError(msg, code=err.get("code"))

            while not (stop_event and stop_event.is_set()):
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=self.timeout)
                except asyncio.TimeoutError:
                    continue
                msg = json.loads(raw)
                if msg.get("method") == "eth_subscription":
                    header = (msg.get("params") or {}).get("result")
                    if isinstance(header, dict):
                        yield header
