# Stablecoin Support on Ethereum (ETH, USDT, USDC)

## Shared Fee Market Principle

Native ETH, USDT (ERC-20), and USDC (ERC-20) execute on the same Ethereum L1 gas market.
Block inclusion depends on the **priority fee per unit of gas** (`tip_wei = effective_gas_price - base_fee_per_gas`), not on which ERC-20 token is being transferred. Therefore, TipBound uses **one shared Ethereum priority-fee model family** across ETH, USDT, and USDC rather than training redundant per-token models.

What differs across assets is **gas consumption** (`gas_used`):

```text
estimated_transaction_cost_wei = estimated_gas_used * (base_fee_wei + recommended_tip_wei)
```

ERC-20 transfers do not consume uniform gas: USDT and USDC have different contract implementations, and cold vs. warm storage slot writes change gas usage.

## Verified Mainnet Contract Addresses

All queries filter by lower-case contract address, never by token symbol alone:

| Asset | Standard | Mainnet Contract Address | Decimals | Verification Source |
|---|---|---|---|---|
| ETH | Native | `N/A` | 18 | Ethereum protocol |
| USDT | ERC-20 | `0xdac17f958d2ee523a2206206994597c13d831ec7` | 6 | Tether Supported Protocols (`tether.to`) |
| USDC | ERC-20 | `0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48` | 6 | Circle Developer Docs (`developers.circle.com`) |

## Extraction

Run a short, partition-pruned dry run and extraction of per-asset gas usage:

```bash
python scripts/extract_token_transfers.py --days 7 --dry-run
python scripts/extract_token_transfers.py --days 7
```

This module is intentionally decoupled from the primary block-level priority-fee pipeline so it never blocks model training or increases primary extraction cost.
