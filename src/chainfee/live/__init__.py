"""Live Ethereum JSON-RPC ingestion, feature-parity aggregation, and local SQLite persistence."""
from chainfee.live.aggregate import FeatureParityError, aggregate_block_receipts, build_live_features
from chainfee.live.rpc import (
    EthereumRPCClient,
    RPCError,
    RPCMethodUnsupportedError,
    RPCUnavailableError,
)
from chainfee.live.store import LiveBlockStore

__all__ = [
    "EthereumRPCClient",
    "FeatureParityError",
    "LiveBlockStore",
    "RPCError",
    "RPCMethodUnsupportedError",
    "RPCUnavailableError",
    "aggregate_block_receipts",
    "build_live_features",
]
