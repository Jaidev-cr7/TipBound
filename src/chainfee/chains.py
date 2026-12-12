"""Multi-chain fee-estimator interfaces.

Fee markets differ fundamentally across chains, so each chain gets its own estimator
implementation behind a common interface:

* Ethereum (ETH, USDT ERC-20, USDC ERC-20): shared EIP-1559 gas market -> ONE priority-fee model
  family. Assets differ only in gas consumption, not in the tip required for inclusion.
* Bitcoin (BTC): sat/vB fee-rate market (not implemented).
* Tron (TRX, USDT TRC-20): bandwidth / energy resource model (not implemented).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class AssetSpec:
    chain: str
    symbol: str
    kind: str  # "native" | "erc20" | "trc20"
    contract_address: str | None = None
    decimals: int | None = None
    source: str | None = None  # where the contract address was verified


# Contract addresses verified against issuer documentation (see docs/STABLECOINS.md).
ETHEREUM_ASSETS: dict[str, AssetSpec] = {
    "ETH": AssetSpec("ethereum", "ETH", "native", None, 18, "native asset"),
    "USDT": AssetSpec(
        "ethereum", "USDT", "erc20", "0xdac17f958d2ee523a2206206994597c13d831ec7", 6,
        "https://tether.to/en/supported-protocols",
    ),
    "USDC": AssetSpec(
        "ethereum", "USDC", "erc20", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", 6,
        "https://developers.circle.com/stablecoins/usdc-contract-addresses",
    ),
}

PLANNED_CHAINS = {
    "bitcoin": {"assets": ["BTC"], "unit": "sat/vB", "status": "planned"},
    "tron": {"assets": ["TRX", "USDT"], "unit": "bandwidth/energy (sun)", "status": "planned"},
}


class FeeEstimator(ABC):
    chain: str
    unit: str

    @abstractmethod
    def supported_assets(self) -> list[str]: ...

    @abstractmethod
    def recommend(self, *, asset: str, horizon: int, probability: float, recent: object) -> dict: ...


class NotImplementedChainEstimator(FeeEstimator):
    def __init__(self, chain: str):
        self.chain = chain
        self.unit = PLANNED_CHAINS[chain]["unit"]

    def supported_assets(self) -> list[str]:
        return list(PLANNED_CHAINS[self.chain]["assets"])

    def recommend(self, **_: object) -> dict:
        raise NotImplementedError(f"{self.chain} fee estimation is planned but not implemented")
