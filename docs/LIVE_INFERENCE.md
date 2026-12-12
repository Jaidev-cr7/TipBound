# Live Ethereum Inference Architecture

TipBound supports three explicit inference modes configured via `INFERENCE_MODE` (or per-request `inference_mode` override):

1. **`historical`** (default): Scores against the latest extracted Parquet snapshot (`data/processed/ethereum_block_features.parquet`), requiring zero RPC credentials.
2. **`live`**: Uses newly mined Ethereum blocks ingested in real time by `LiveBlockCollector` (`src/chainfee/live/collector.py`). Refuses to serve stale or incomplete data (returns HTTP `503`).
3. **`explicit`**: Requires caller-supplied `recent_network_features` (`base_fee_per_gas_wei`, `gas_used`, `gas_limit`).

## RPC Integration and Provider Requirements

Implemented in `src/chainfee/live/rpc.py` (`EthereumRPCClient`):

- **Endpoints**: Configured via `ETH_RPC_HTTP_URL`, optional `ETH_RPC_FALLBACK_HTTP_URL`, and optional `ETH_RPC_WS_URL` in `.env`. Credentials and provider URLs are never hardcoded or committed.
- **RPC methods used**:
  - `eth_subscribe("newHeads")` (WebSocket new block notifications; automatically falls back to HTTP `eth_blockNumber` polling if `ETH_RPC_WS_URL` is omitted or unsupported).
  - `eth_blockNumber` (head discovery and polling fallback).
  - `eth_getBlockByNumber` (block header + transaction hashes).
  - `eth_getBlockReceipts` (single-call receipt retrieval when supported by the provider).
  - `eth_getTransactionReceipt` (automatic bounded-concurrency batched fallback when `eth_getBlockReceipts` returns `-32601` / unsupported).
  - `eth_feeHistory` (exposed for diagnostics only; **never** substituted for transaction-weighted training features).
- **Resilience**: Exponential backoff reconnects, bounded concurrency (`max_concurrency=4`), batched receipt calls (`receipt_batch_size=25`), missed-block gap detection and ordered backfill on startup or reconnect, duplicate-block prevention, and graceful FastAPI lifespan shutdown.

## Feature Parity Strategy

The 18 trained LightGBM models expect the exact 89 features computed by `src/chainfee/features/build.py` from `sql/ethereum/extract_block_features.sql`:

- Training tip percentiles (`p10`–`p99`) are **transaction-count-weighted** percentiles over strictly positive tips (`effective_gas_price - base_fee_per_gas`), computed in exact integer Wei arithmetic.
- By contrast, Ethereum's `eth_feeHistory` returns **gas-weighted** reward percentiles, which are not mathematically equivalent.
- Therefore, `src/chainfee/live/aggregate.py` (`aggregate_block_receipts`) retrieves complete block receipts, computes exact integer Wei tips and transaction-count-weighted percentiles, preserves `NULL`/`NaN` for empty or zero-tip-only blocks, and delegates rolling windows (`1, 3, 10, 50` blocks), causal EWMs (`halflife=5, 20`), and temporal encodings directly to `prepare_blocks()` and `build_features()`.
- **Fail-closed parity**: If `baseFeePerGas` is missing or receipt count does not match the block's transaction count, aggregation raises `FeatureParityError` rather than feeding incompatible vectors into model artifacts.
- Verified by `tests/test_feature_parity.py`: live-aggregated and historical feature matrices match bit-for-bit across all 89 columns (`float32`).

## Rolling Feature Store and Freshness

- Persisted locally in SQLite WAL mode (`data/live/live_blocks.db`, gitignored) via `LiveBlockStore`.
- Warm-up buffer: `LIVE_BLOCK_BUFFER_SIZE=256` (reproduces `ewm20` to `< 1e-3` relative error); minimum `min_ready_blocks=51` required before serving live recommendations.
- On restart, `LiveBlockCollector.recover_from_store()` reloads recent blocks immediately and backfills only the gap since shutdown.
- **Staleness guard**: If the newest buffered block is older than `stale_after_seconds` (`90s`, ~7.5 missed slots), `/live/metrics` and `POST /recommend` (in `live` mode) return HTTP `503`.

## Experimental Public-Mempool Collector

`src/chainfee/live/mempool.py` (`MempoolObserver`) provides an optional, standalone observer for `eth_subscribe("newPendingTransactions")` persisted to `data/live/mempool_observations.db`. It records first-seen timestamps, fee parameters, inclusion delay, and same-`(sender, nonce)` replacements.

**Limitations**: Public mempool feeds only reflect transactions reaching the connected node's local pool; private order flow (MEV relays, Flashbots Protect, builder RPCs) is not observable, and pending feeds are provider-dependent. This experimental dataset is kept strictly separate from confirmed-block training labels.

## Enabling Live Inference

```bash
# In TipBound/.env:
ETH_RPC_HTTP_URL=https://<your-ethereum-mainnet-rpc>
ETH_RPC_WS_URL=wss://<your-ethereum-mainnet-ws>   # optional; falls back to HTTP polling
INFERENCE_MODE=live
ENABLE_LIVE_INFERENCE=true
ENABLE_ADAPTIVE_CALIBRATION=true                  # optional online ACI updates
ACI_STEP_SIZE=0.05
LIVE_BLOCK_BUFFER_SIZE=256
LIVE_RPC_TIMEOUT=15

# Start backend and dashboard:
cd TipBound && make serve
cd TipBound && make frontend
```
