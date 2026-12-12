# TipBound — Calibrated Blockchain Transaction Fee Intelligence

TipBound (`chainfee`) is a read-only blockchain analytics and machine learning system for estimating Ethereum EIP-1559 transaction priority fees (tips). Given recent Ethereum network conditions, a target confirmation horizon ($k \in \{1, 3, 10\}$ blocks), and a desired inclusion probability ($p \in \{0.50, 0.90, 0.95\}$), TipBound predicts the minimum priority fee required to clear a historical inclusion-threshold proxy and pairs it with a deterministic EIP-1559 next-block base-fee calculation.

The project is strictly read-only analytics: it never handles wallets, private keys, transaction signing, fund transfers, or trading execution.

## Table of Contents

- [1. Project Introduction](#1-project-introduction)
- [2. Problem Formulation](#2-problem-formulation)
- [3. System Architecture](#3-system-architecture)
- [4. Dataset and Data Engineering](#4-dataset-and-data-engineering)
- [5. Feature Engineering (All 89 Features)](#5-feature-engineering-all-89-features)
- [6. Deterministic EIP-1559 Base-Fee Implementation](#6-deterministic-eip-1559-base-fee-implementation)
- [7. Machine Learning Methodology](#7-machine-learning-methodology)
- [8. Conformal Calibration](#8-conformal-calibration)
- [9. Temporal Splitting and Leakage Prevention](#9-temporal-splitting-and-leakage-prevention)
- [10. Evaluation Methodology](#10-evaluation-methodology)
- [11. Results and Discussion](#11-results-and-discussion)
- [12. Dashboard and API](#12-dashboard-and-api)
- [13. Ethereum Stablecoin Support](#13-ethereum-stablecoin-support)
- [14. Repository Structure](#14-repository-structure)
- [15. Installation and Reproduction](#15-installation-and-reproduction)
- [16. Engineering Considerations](#16-engineering-considerations)
- [17. Limitations and Future Work](#17-limitations-and-future-work)
- [18. Technical Interview Guide](#18-technical-interview-guide)

---

## 1. Project Introduction

### What Problem TipBound Solves

Under Ethereum's EIP-1559 fee market, every transaction specifies two fee parameters: a **base fee** burned by the protocol and a **priority fee (tip)** paid to the block proposer/builder to incentivize inclusion. While the next block's base fee is a deterministic function of the current block header, the priority fee needed for timely inclusion fluctuates continuously with short-term demand, block fullness, and time-of-day traffic.

Most wallet estimators (such as `eth_feeHistory`-style heuristics) compute tips by averaging a fixed high percentile (for example, `p50` or `p75`) over the last few blocks. That approach has two structural drawbacks:

1. **Systemic overpayment in calm regimes**: Taking a high per-block percentile (`p75`) bids against the top quartile of tips even when transactions near the bottom decile (`p10`) are consistently being confirmed.
2. **Uncalibrated confidence**: Labels such as "Low", "Medium", and "Fast" do not correspond to a measured probability of clearing the inclusion threshold within a specified number of blocks.

### What TipBound Predicts and Who Uses It

TipBound reframes fee estimation as **calibrated conditional quantile regression**:

- **Input**: Recent Ethereum block state (up to block $t$), desired confirmation horizon $k \in \{1, 3, 10\}$ blocks, target probability $p \in \{0.50, 0.90, 0.95\}$, and asset (`ETH`, `USDT`, or `USDC`).
- **Output**: Calibrated priority fee (Gwei and Wei), deterministic current and next base fee, worst-case `maxFeePerGas` over the $k$-block horizon, and asset-specific total cost estimate using on-chain measured gas consumption.

Intended users include:

- **Exchanges, custodians, and stablecoin payment desks** sending high volumes of ETH, USDT, and USDC transfers where reducing tip overpayment without missing confirmation SLAs lowers operating costs.
- **Wallet providers** replacing heuristic gas presets with statistically calibrated horizon/probability tiers.
- **DeFi protocols, bridges, and automation keepers** balancing urgent execution (`k=1, p=0.95`) against cost-sensitive background settlement (`k=10, p=0.50`–`0.90`).
- **Infrastructure and analytics teams** consuming read-only fee intelligence over HTTP (`POST /recommend`).

### What Differentiates This Approach

- **Separation of deterministic and stochastic components**: The next base fee is computed via exact integer Wei EIP-1559 arithmetic (`src/chainfee/features/eip1559.py`), never learned by ML.
- **Real, budget-guarded blockchain data**: Extracted directly from Google BigQuery's live Ethereum mainnet dataset (`1,312,760` blocks across 6 months) with mandatory dry runs, byte caps, and SHA-256 manifests.
- **Leakage-verified temporal pipeline**: Strict chronological `60/10/15/15` splits with 64-block purge gaps, verified by automated future-perturbation and prefix-truncation tests.
- **Post-hoc split-conformal calibration**: Quantile predictions are calibrated on an independent chronological calibration split (`196,885` blocks) and evaluated on a completely unseen test split.

---

## 2. Problem Formulation

### Core Definitions

- **Base fee** ($B_t$, in Wei): Protocol-mandated minimum gas price burned per unit of gas in block $t$.
- **Effective gas price** ($G_{t,i}$, in Wei): Actual gas price paid by transaction $i$ in block $t$ (from transaction receipts).
- **Priority fee / tip** ($\tau_{t,i}$, in Wei):
  $$\tau_{t,i} = G_{t,i} - B_t$$
- **Confirmation horizon** ($k \in \{1, 3, 10\}$): Maximum number of subsequent blocks ($t+1, \dots, t+k$) allowed for inclusion after submission at block $t$.
- **Target inclusion probability** ($p \in \{0.50, 0.90, 0.95\}$): Nominal probability that a recommended tip clears the $k$-block inclusion-threshold proxy.

### Historical Inclusion-Threshold Proxy

For each block $t$, we define a per-block inclusion-threshold proxy $\theta_t$ as the $q$-th percentile of **strictly positive** confirmed tips in block $t$ (`APPROX_QUANTILES` in BigQuery):

- **Primary proxy**: $q = 10$ (`p10_tip_wei`).
- **Alternative proxy evaluated**: $q = 25$ (`p25_tip_wei`).

For a transaction submitted immediately after block $t$ with horizon $k$, clearing **at least one** of the next $k$ blocks requires beating the minimum threshold observed across blocks $t+1$ through $t+k$:

$$\text{target}(t, k) = \min\big(\theta_{t+1},\ \theta_{t+2},\ \dots,\ \theta_{t+k}\big)$$

Missing-threshold policy (implemented in [src/chainfee/labels/targets.py](src/chainfee/labels/targets.py)):

- Empty blocks or blocks with zero positive-tip transactions retain `NULL` thresholds (never silently filled with zero) and contribute no constraint to the window minimum.
- If fewer than `min_observed_in_window = 1` blocks in $t+1 \dots t+k$ have an observed threshold, or if the window extends past the end of the dataset, $\text{target}(t, k)$ is `NaN` and excluded from training and evaluation.

### Why This Is a Proxy, Not Mempool Ground Truth

Confirmed blockchain tables (`blocks`, `receipts`) only record transactions that were **already included** in canonical blocks. They do not record the pending mempool state, dropped transactions, private order flow (such as Flashbots/MEV bundles), or proprietary block-builder ordering policies. Consequently, $\text{target}(t, k)$ is a **historical confirmed-block proxy** for competitive inclusion—not directly observed ground truth for whether an arbitrary pending transaction would have been mined.

---

## 3. System Architecture

```mermaid
flowchart LR
    BQ["Google BigQuery<br/>goog_blockchain_ethereum_mainnet_us"] --> SQL["Partition-Pruned SQL<br/>(Dry Run + Byte Caps)"]
    SQL --> PQ["Monthly & Combined Parquet<br/>(1.31M Blocks + SHA-256 Manifest)"]
    PQ --> VAL["Data Validation<br/>(19 Checks + EIP-1559 Exact Match)"]
    VAL --> FE["Causal Feature Engineering<br/>(89 Features, t-only)"]
    VAL --> LBL["Forward-Min Labels<br/>target(t,k) for p10 & p25"]
    FE --> LGBM["LightGBM Quantile Regression<br/>(18 Models, Log-Wei Space)"]
    LBL --> LGBM
    LGBM --> CAL["Split-Conformal Calibration<br/>(196,885 Calibration Blocks)"]
    CAL --> EVAL["Held-Out Test Evaluation<br/>& Replay Simulator"]
    CAL --> API["FastAPI Service<br/>(/health, /recommend, /overview)"]
    EVAL --> API
    API --> UI["React + Vite Dashboard<br/>(Plain JS)"]
```

| Layer | Modules | Responsibility |
|---|---|---|
| **BigQuery Client & Schema** | `src/chainfee/data/bq.py`, `schema.py`, `sql.py` | Connects via ADC, auto-detects dataset location (`US`), resolves live column names without hardcoding, enforces dry runs and `maximum_bytes_billed` caps, retries transient errors. |
| **Extraction & Manifests** | `src/chainfee/data/extract.py`, `scripts/extract_ethereum.py` | Extracts monthly resumable Parquet chunks with atomic `.tmp` renames and writes SHA-256 checksums and job metadata to `data/manifests/`. |
| **Validation** | `scripts/validate_ethereum_data.py` | Verifies schema types, block continuity, timestamp monotonicity, gas bounds, tip validity, and exact EIP-1559 base-fee transitions; writes `docs/DATA_QUALITY_REPORT.md`. |
| **Features & EIP-1559** | `src/chainfee/features/build.py`, `eip1559.py` | Reindexes contiguous block numbers, computes 89 causal `float32` features, and computes exact integer-Wei EIP-1559 next base fees. |
| **Labels & Splitting** | `src/chainfee/labels/targets.py`, `models/splits.py` | Constructs leakage-free forward-min targets and purged chronological `60/10/15/15` splits. |
| **Training & Calibration** | `src/chainfee/models/quantile.py`, `calibration/conformal.py`, `scripts/train_models.py` | Runs validation grid search, trains 18 CPU-only LightGBM quantile regressors, and fits one-sided split-conformal corrections. |
| **Evaluation & Replay** | `src/chainfee/evaluation/metrics.py`, `replay.py`, `scripts/evaluate_models.py` | Evaluates calibrated/uncalibrated models and Baselines A & B on the held-out test split, runs prefix-truncation leakage checks, and generates plots and `EVALUATION.md`. |
| **Stablecoin Gas Module** | `src/chainfee/chains.py`, `data/token_transfers.py`, `scripts/extract_token_transfers.py` | Measures on-chain gas usage for ETH, USDT, and USDC separately from the shared priority-fee estimator. |
| **Backend & Frontend** | `backend/app/`, `frontend/src/` | Serves real-time calibrated fee recommendations via FastAPI (`HTTP 503` if artifacts are missing) and renders the React dashboard. |

---

## 4. Dataset and Data Engineering

### Source Dataset and Table Relationships

TipBound queries Google Cloud's official Blockchain Analytics Ethereum Mainnet dataset:

- **Dataset**: `bigquery-public-data.goog_blockchain_ethereum_mainnet_us` (auto-detected location: `US`, 12 tables; see [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md)).
- **Primary fee extraction**: Joins `blocks` and `receipts` on `block_number` (preferring `receipts` over `transactions` because `receipts` already contains `effective_gas_price`, avoiding an unnecessary three-way join).
- **Stablecoin gas extraction**: Joins `token_transfers`, `receipts`, and `transactions` on `transaction_hash` over a short 7-day window to isolate plain native ETH transfers (`input = '0x' AND value > 0`) and single-transfer direct ERC-20 `transfer()` calls (`receipts.to_address = token_transfers.address`).

```mermaid
flowchart TD
    B["blocks<br/>block_number, block_timestamp,<br/>base_fee_per_gas, gas_used, gas_limit"] -->|JOIN on block_number| AGG["Per-Block Aggregation<br/>tip_wei = effective_gas_price - base_fee_per_gas<br/>(BIGNUMERIC arithmetic + APPROX_QUANTILES)"]
    R["receipts<br/>block_number, block_timestamp,<br/>effective_gas_price, gas_used"] -->|JOIN on block_number| AGG
    AGG --> CHUNK["Monthly Parquet Chunks<br/>data/raw/ethereum/ethereum_blocks_YYYY_MM.parquet"]
    CHUNK --> COMB["Sorted Combined Parquet<br/>data/processed/ethereum_block_features.parquet"]
    COMB --> MAN["Manifest + SHA-256<br/>data/manifests/ethereum_extraction_manifest.json"]
```

### Extraction Scope and Cost Governance

From [data/manifests/ethereum_extraction_manifest.json](data/manifests/ethereum_extraction_manifest.json):

- **Extraction interval**: `[2026-06-12T04:00:00Z, 2026-12-12T04:00:00Z)` (half-open UTC, 6 months ending 1 hour before the latest indexed block `26,612,073` to avoid incomplete tail blocks).
- **Blocks extracted**: **1,312,760** contiguous blocks (`25,298,857` to `26,611,616`) across **7 monthly chunks** (`2026_06` through `2026_12`).
- **Partition pruning & precision**: Timestamp predicates (`>= @start_ts AND < @end_ts`) are applied directly to every table alias. All Wei subtraction and quantile aggregation run in `BIGNUMERIC` before `SAFE_CAST(... AS INT64)`. No `SELECT *` is used anywhere.
- **Safety caps**: Every query runs a BigQuery dry run first and is blocked if it exceeds `BQ_MAX_BYTES_BILLED` (`50 GiB` default) or `BQ_TOTAL_BYTES_BUDGET` (`300 GiB` default). Executed jobs set `maximum_bytes_billed` explicitly.
- **Actual cost processed**:
  - 6-month block extraction: **16.175 GiB** dry-run estimate → **9.26 GB (8.63 GiB)** actually processed / **9.27 GB** billed across 7 monthly jobs.
  - 7-day stablecoin gas extraction: **18.475 GiB** processed / **18.476 GiB** billed.
- **Local storage (Zstd Parquet)**: `81 MiB` raw monthly chunks + `71 MiB` combined sorted `ethereum_block_features.parquet`. Intermediate writes go to `.tmp` files and are atomically renamed (`os.replace`) only after read-back row verification. Completed chunks are skipped on re-runs only if timestamps, rendered SQL SHA-256, schema version, and file SHA-256 all match the manifest.

### Data Validation Summary

[scripts/validate_ethereum_data.py](scripts/validate_ethereum_data.py) ran 19 automated checks against the downloaded dataset ([docs/DATA_QUALITY_REPORT.md](docs/DATA_QUALITY_REPORT.md)):

- **Result**: **19 PASS, 0 FAIL, 0 WARN**.
- **Integrity**: 0 duplicate blocks, 0 missing block numbers in `[25298857, 26611616]`, 0 non-increasing timestamps, 0 blocks with `gas_used > gas_limit`, 0 negative tips, 0 `INT64` overflows, 0 missing receipts (`header_transaction_count == receipt_count` in every block), and 0 tip-percentile monotonicity violations.
- **Observed anomalies documented**: 287 empty blocks (`0` transactions), 355 blocks (`0.0270%`) with no positive-tip transactions (`NULL` `p10_tip_wei`), and 4,813 block intervals exceeding 12 seconds (missed validator slots).
- **EIP-1559 check**: **1,312,759 / 1,312,759** exact Wei-level matches against actual next-block base fees.

---

## 5. Feature Engineering (All 89 Features)

Features are built in [src/chainfee/features/build.py](src/chainfee/features/build.py) on a contiguously reindexed `block_number` frame (`prepare_blocks`) and cast to `float32`. Every feature at block $t$ uses information from blocks $\le t$ only (trailing windows inclusive of $t$; causal EWMs; no centered windows or negative shifts). Tip and base-fee levels are transformed via $\ln(\text{wei} / 10^9)$ (log-Gwei) to stabilize the heavy right tail of gas auctions.

### Complete Feature Catalog (89 Features)

| Group | Count | Feature Names | Window / Calculation | Rationale |
|---|---:|---|---|---|
| **Base-Fee & EIP-1559 State** | 3 | `log_base_fee`, `log_next_base_fee`, `next_base_fee_change` | Block $t$ (`next_base_fee / base_fee - 1`) | Captures current fee regime and deterministic next-block base-fee pressure. |
| **Current-Block Tip Distribution** | 9 | `log_p10_tip`, `log_p25_tip`, `log_p50_tip`, `log_p75_tip`, `log_p90_tip`, `log_p95_tip`, `log_p99_tip`, `log_min_pos_tip`, `log_mean_pos_tip` | Block $t$ ($\ln(\text{tip\_wei}/10^9)$ for positive tips) | Summarizes the full shape, lower tail, and skew of priority fees in the latest block. |
| **Current-Block Congestion & Activity** | 7 | `fullness`, `tx_count`, `nonzero_tip_count`, `zero_tip_share`, `gas_limit_m`, `threshold_missing`, `row_missing` | Block $t$ (`gas_used / gas_limit`, `gas_limit / 1e6`, indicators) | Measures block space scarcity, transaction volume, zero-tip prevalence, and missing-block/empty-block flags. |
| **Rolling 3-Block Statistics** | 18 | `log_p10_tip_{mean,std,min,max}3`, `log_p25_tip_{mean,std,min,max}3`, `log_p50_tip_mean3`, `log_p90_tip_mean3`, `log_base_fee_{mean,std}3`, `fullness_{mean,std}3`, `tx_count_mean3`, `zero_tip_share_mean3`, `nonzero_tip_count_mean3`, `threshold_missing_mean3` | Trailing 3 blocks (~36 s), `min_periods=1` | Captures immediate short-term fee spikes, volatility, and local minima matching the $k=3$ horizon. |
| **Rolling 10-Block Statistics** | 18 | `log_p10_tip_{mean,std,min,max}10`, `log_p25_tip_{mean,std,min,max}10`, `log_p50_tip_mean10`, `log_p90_tip_mean10`, `log_base_fee_{mean,std}10`, `fullness_{mean,std}10`, `tx_count_mean10`, `zero_tip_share_mean10`, `nonzero_tip_count_mean10`, `threshold_missing_mean10` | Trailing 10 blocks (~2 min), `min_periods=1` | Smooths single-block builder noise and aligns with the $k=10$ confirmation window. |
| **Rolling 50-Block Statistics** | 18 | `log_p10_tip_{mean,std,min,max}50`, `log_p25_tip_{mean,std,min,max}50`, `log_p50_tip_mean50`, `log_p90_tip_mean50`, `log_base_fee_{mean,std}50`, `fullness_{mean,std}50`, `tx_count_mean50`, `zero_tip_share_mean50`, `nonzero_tip_count_mean50`, `threshold_missing_mean50` | Trailing 50 blocks (~10 min), `min_periods=1` | Captures medium-term congestion level and variance across ~10 minutes of blocks. |
| **Causal Exponential Moving Averages** | 4 | `log_p10_tip_ewm5`, `fullness_ewm5`, `log_p10_tip_ewm20`, `fullness_ewm20` | Causal EWM, half-lives 5 & 20 blocks (`ignore_na=True`) | Weights recent blocks smoothly while remaining reproducible to $<10^{-3}$ relative error from a 256-block inference window. |
| **Base-Fee Momentum & Target Pressure** | 5 | `base_fee_trend1`, `base_fee_trend3`, `base_fee_trend10`, `base_fee_trend50`, `above_target_share10` | `log_base_fee - shift(k)` for $k \in \{1,3,10,50\}$; fraction of last 10 blocks with `fullness > 0.5` | Detects accelerating or cooling demand regimes before tip percentiles fully react. |
| **Temporal & Slot Cadence** | 7 | `block_interval_s`, `block_interval_mean10`, `hour_sin`, `hour_cos`, `hour_utc`, `dow`, `is_weekend` | Timestamp diff `ts - ts.shift(1)`, 10-block mean, UTC cyclical/calendar encodings | Captures missed slots (which accumulate extra pending transactions) and diurnal/weekday global demand cycles. |

**Total**: $3 + 9 + 7 + 18 + 18 + 18 + 4 + 5 + 7 = \mathbf{89}$ features.

---

## 6. Deterministic EIP-1559 Base-Fee Implementation

### Why Base Fees Are Not Learned by ML

Ethereum's London upgrade (EIP-1559) specifies an exact deterministic transition rule from parent block $t$ to child block $t+1$. Training an ML model to predict $B_{t+1}$ would introduce unnecessary approximation error into a protocol constant. TipBound implements the exact specification in Python arbitrary-precision integers ([src/chainfee/features/eip1559.py](src/chainfee/features/eip1559.py)) to eliminate floating-point rounding and `int64` multiplication overflow.

### Mathematical Formula

With `ELASTICITY_MULTIPLIER = 2` and `BASE_FEE_MAX_CHANGE_DENOMINATOR = 8`:

$$g_{\text{target}} = \left\lfloor \frac{g_{\text{limit}}}{2} \right\rfloor$$

$$B_{t+1} = \begin{cases}
B_t & \text{if } g_{\text{used}} = g_{\text{target}} \\
B_t + \max\!\left(\left\lfloor \dfrac{\lfloor B_t \cdot (g_{\text{used}} - g_{\text{target}}) / g_{\text{target}} \rfloor}{8} \right\rfloor,\ 1\right) & \text{if } g_{\text{used}} > g_{\text{target}} \\
B_t - \left\lfloor \dfrac{\lfloor B_t \cdot (g_{\text{target}} - g_{\text{used}}) / g_{\text{target}} \rfloor}{8} \right\rfloor & \text{if } g_{\text{used}} < g_{\text{target}}
\end{cases}$$

For the suggested `maxFeePerGas` over a $k$-block horizon, `max_base_fee_after(next_base, k)` iterates the exact worst-case full-block step $b \leftarrow b + \max(\lfloor b / 8 \rfloor, 1)$ for $k-1$ additional blocks and adds the calibrated priority fee.

### Worked Example (From Unit Tests)

From [tests/test_eip1559.py](tests/test_eip1559.py):

- Suppose $B_t = 10{,}000{,}000{,}000\text{ wei}$ ($10\text{ Gwei}$), $g_{\text{limit}} = 30{,}000{,}000$, so $g_{\text{target}} = 15{,}000{,}000$.
- For a completely full block ($g_{\text{used}} = 30{,}000{,}000$):
  $$\Delta = \lfloor 10{,}000{,}000{,}000 \cdot 15{,}000{,}000 / 15{,}000{,}000 / 8 \rfloor = 1{,}250{,}000{,}000\text{ wei}$$
  $$B_{t+1} = 11{,}250{,}000{,}000\text{ wei}\ (11.25\text{ Gwei},\ +12.5\%)$$
- For a tiny base fee ($B_t = 7\text{ wei}$) with $g_{\text{used}} = g_{\text{target}} + 1$: the proportional delta floors to `0`, and the `max(delta, 1)` rule yields $B_{t+1} = 8\text{ wei}$.

### Historical Blockchain Verification

Across all **1,312,759** consecutive parent-child block transitions in the downloaded 6-month Ethereum dataset, `next_base_fee_array` matched the actual next block's `base_fee_per_gas_wei` **1,312,759 / 1,312,759 times (100.0000%)** with zero discrepancies.

---

## 7. Machine Learning Methodology

### Why LightGBM Quantile Regression

- **Quantile regression** directly optimizes the asymmetric pinball loss for a target probability $\alpha = p$, outputting conditional upper quantiles instead of conditional means (which are distorted by extreme MEV-driven fee spikes).
- **Log-space modeling**: Quantiles are equivariant under strictly increasing transforms ($Q_p(\ln Y \mid X) = \ln Q_p(Y \mid X)$). Training on $y = \ln(\text{target\_wei})$ and mapping back via $\exp(\hat{y})$ handles tips spanning more than 10 orders of magnitude (`1 wei` to `>2,400 Gwei`) without exploding gradients.
- **LightGBM on CPU**: Histogram-based GBDTs natively handle `NaN` values (such as empty-block features), train deterministically on 787K rows × 89 features on a 16 GB laptop CPU in ~20–125 seconds per model, and execute single-row inference in sub-millisecond latency.

### Model Configurations

TipBound trains **9 primary configurations** for `threshold_percentile = 10` plus **9 alternative configurations** for `threshold_percentile = 25` (**18 models total**):

- **Horizons**: $k \in \{1, 3, 10\}$ blocks. Longer horizons take the minimum over more future blocks, lowering the conditional target distribution and required tip while increasing worst-case base-fee headroom.
- **Quantiles**: $p \in \{0.50, 0.90, 0.95\}$. Higher $p$ penalizes under-prediction more heavily in the pinball loss, shifting predictions upward to achieve higher inclusion coverage.

### Hyperparameters and Validation Grid Search

Defined in [configs/ethereum.yaml](configs/ethereum.yaml) and executed in [scripts/train_models.py](scripts/train_models.py). A 4-point grid (`num_leaves ∈ {31, 63}` × `min_data_in_leaf ∈ {200, 1000}`) is evaluated on the **validation split only** at $(k=3, p=0.90)$ for each threshold percentile; both `thr10` (`val_pinball = 0.38113`) and `thr25` (`val_pinball = 0.21731`) selected `num_leaves = 63, min_data_in_leaf = 1000`:

| Parameter | Value | Notes |
|---|---|---|
| `objective` / `metric` | `quantile` | Pinball loss at `alpha = p` |
| `learning_rate` | `0.08` | Tuned for CPU runtime with early stopping |
| `num_boost_round` | `800` | `early_stopping_rounds = 50` on validation split |
| `num_leaves` | `63` | Selected via validation grid search |
| `min_data_in_leaf` | `1000` | Selected via validation grid search |
| `feature_fraction` / `bagging_fraction` | `0.8` / `0.8` | `bagging_freq = 1` |
| `lambda_l2` | `1.0` | L2 leaf regularization |
| `seed` / `deterministic` / `device_type` | `42` / `True` / `cpu` | Reproducible CPU-only execution (`force_row_wise = True`) |

---

## 8. Conformal Calibration

### Why Raw Quantile Predictions Drift

Even when a quantile regressor minimizes pinball loss on training and validation sets, finite-sample estimation error and temporal distribution shift cause raw predictions $\hat{q}(x)$ to over- or under-cover on unseen data. For example, on the `p10` `k=3, p=0.95` test split, the uncalibrated LightGBM model (`lgbm_raw`) achieved `97.28%` coverage (over-predicting by `+2.28%` and costing `0.0040 Gwei` on average instead of `0.0027 Gwei`).

### One-Sided Split-Conformal Correction

Implemented in [src/chainfee/calibration/conformal.py](src/chainfee/calibration/conformal.py). Using the independent chronological **calibration split** $\{(x_i, y_i)\}_{i=1}^{n}$ (in log-Wei space, $n = 196{,}885$ for $k \in \{3, 10\}$ and $196{,}854$ for $k = 1$):

1. Compute signed nonconformity residuals:
   $$s_i = y_i - \hat{q}(x_i)$$
2. Sort the residuals in non-decreasing order $s_{(1)} \le s_{(2)} \le \dots \le s_{(n)}$ and select the finite-sample rank:
   $$r = \lceil (n + 1) \cdot p \rceil$$
3. Set the additive log-space correction $c = s_{(r)}$ (or $+\infty$ if $r > n$), and output the calibrated prediction:
   $$\tilde{q}(x) = \hat{q}(x) + c \quad \Longleftrightarrow \quad \tilde{\tau}_{\text{wei}}(x) = \exp\!\big(\hat{q}(x) + c\big)$$

This is explicitly a **one-sided split-conformal correction** of a single upper-quantile regressor (not two-sided CQR). Each model's calibration score array (`*_cal_scores.npy`), rank, sample count, residual quantiles, and correction $c$ are persisted in `artifacts/ethereum/registry.json`.

### Assumptions and Limitations

Under exchangeability between calibration and test points, split-conformal prediction guarantees $\mathbb{P}(Y_{\text{test}} \le \tilde{q}(X_{\text{test}})) \ge p$. **Blockchain fee series are autocorrelated and non-stationary**, violating strict exchangeability. Therefore, conformal calibration does **not** guarantee future real-world transaction inclusion; empirical coverage is always verified separately on the chronological test split, where minor regime drift remains visible (e.g., `k=1, p=0.90` achieved `88.32%` vs nominal `90%`).

---

## 9. Temporal Splitting and Leakage Prevention

Random shuffling of time-ordered blockchain data leaks adjacent-block congestion regimes into training and creates overlapping forward-min labels across splits. TipBound enforces strict chronological splits with a **64-block purge gap** (`purge_blocks = 64`, exceeding both the max horizon `k = 10` and max rolling window `w = 50`) at every boundary ([src/chainfee/models/splits.py](src/chainfee/models/splits.py)):

| Split | Fraction | Block Range (Inclusive) | Rows | UTC Time Span | Role |
|---|---:|---|---:|---|---|
| **Train** | 60% | `25,298,857` – `26,086,396` | 787,540 | `2026-06-12 04:00` → `2026-09-29 23:25` | Model fitting |
| *Purge gap* | — | `26,086,397` – `26,086,460` | 64 | — | Prevents label/window overlap |
| **Validation** | 10% | `26,086,461` – `26,217,716` | 131,256 | `2026-09-29 23:38` → `2026-10-18 06:40` | Grid search & early stopping |
| *Purge gap* | — | `26,217,717` – `26,217,780` | 64 | — | Prevents label/window overlap |
| **Calibration** | 15% | `26,217,781` – `26,414,665` | 196,885 | `2026-10-18 06:53` → `2026-11-14 17:17` | Split-conformal correction |
| *Purge gap* | — | `26,414,666` – `26,414,729` | 64 | — | Prevents label/window overlap |
| **Test** | 15% | `26,414,730` – `26,611,616` | 196,887 | `2026-11-14 17:30` → `2026-12-12 03:59` | Final held-out evaluation |

### Automated Leakage Tests

1. **Future-perturbation test** (`tests/test_features.py::test_features_do_not_use_future_blocks`): Multiplies all fee/gas columns and shifts timestamps for blocks $> t$; asserts features at blocks $\le t$ remain bit-identical.
2. **Prefix-truncation test** (`tests/test_features.py::test_truncation_equivalence` and `src/chainfee/evaluation/replay.py::strict_truncation_check`): Recomputes features and calibrated predictions from `raw[:t+1]` only and compares against vectorized predictions; achieved **5/5 exact matches** (`rtol=1e-3`) on sampled test blocks.
3. **Baseline causality test** (`tests/test_labels_calibration.py::test_baselines_causal`): Verifies Baseline A uses only blocks $\le t$ and Baseline B shifts `target(t, k)` by $k$ blocks so only fully realized past targets are visible at block $t$.

---

## 10. Evaluation Methodology

Implemented in [src/chainfee/evaluation/metrics.py](src/chainfee/evaluation/metrics.py), [replay.py](src/chainfee/evaluation/replay.py), and [scripts/evaluate_models.py](scripts/evaluate_models.py).

### Metrics

- **Pinball loss (log space)**: $\mathcal{L}_p(y, \hat{q}) = \frac{1}{N}\sum \max(p(y_i - \hat{q}_i),\ (p-1)(y_i - \hat{q}_i))$ where $y_i = \ln(\text{target\_wei}_i)$.
- **Empirical coverage**: Fraction of test blocks where $\text{recommended\_tip} \ge \text{target}(t, k)$.
- **Coverage gap**: $\text{empirical coverage} - p$.
- **Mean & median recommended priority fee (Gwei)**: Average tip recommended across the test split.
- **Matched-coverage mean fee (diagnostic)**: Mean fee after a post-hoc multiplicative rescaling that forces test coverage to equal $p$ exactly, isolating ranking efficiency from calibration bias.
- **Top-5% high-congestion coverage**: Coverage and mean tip restricted to the highest 5% of test blocks by `base_fee_per_gas_wei`.

### Baselines

- **Baseline A (Wallet heuristic, `baseline_a_wallet_p{25,50,75}`)**: Rolling 10-block mean of per-block tip percentiles (`p25` for $p=0.50$, `p50` for $p=0.90$, `p75` for $p=0.95$), mirroring `eth_feeHistory` wallet presets.
- **Baseline B (Rolling empirical quantile, `baseline_b_empirical`)**: Rolling 300-block empirical $p$-quantile of past **fully realized** targets (`target.shift(k)`).

### Historical Replay Simulator

`run_replay` steps through every valid submission point in the held-out test split (`196,884` submissions for `k=3`), tests each policy's causal recommendation against the subsequent $k$-block proxy target, records proxy inclusion rate, mean tip, reference ETH transfer cost ($21{,}000 \times (B_{t+1} + \text{tip})$), and high-congestion success rate.

---

## 11. Results and Discussion

Verified held-out test results for the primary `p10` proxy at **`k = 3` blocks, `p = 0.95`** (`196,884` replay submissions, `model_version: eth-20261212-3e083bb1`; complete 18-model metrics in [EVALUATION.md](EVALUATION.md)):

| Policy | Empirical Coverage | Gap vs 0.95 | Pinball Loss (log) | Mean Tip (Gwei) | Matched-Cov Mean (Gwei) | Top-5% Congestion Coverage |
|---|---:|---:|---:|---:|---:|---:|
| **`lgbm_calibrated`** | **95.00%** | **+0.00%** | **0.27539** | **0.0027** | **0.0027** | **95.26%** |
| `lgbm_raw` | 97.28% | +2.28% | 0.27954 | 0.0040 | 0.0027 | 97.16% |
| `baseline_a_wallet_p75` | 99.99% | +4.99% | 0.57167 | 0.9686 | 0.0012 | 99.99% |
| `baseline_b_empirical` | 95.16% | +0.16% | 0.28633 | 0.0068 | 0.0068 | 94.02% |

### Interpreting the Results

- **Calibration effectiveness**: Split-conformal calibration brings `lgbm_raw` from `97.28%` (`0.0040 Gwei`) down to **`95.00%`** (`0.0027 Gwei`) on unseen test blocks while improving pinball loss (`0.27954 → 0.27539`) and maintaining **`95.26%`** coverage during the top 5% most congested test periods.
- **Comparison against Baseline B**: At essentially identical coverage (`95.00%` vs `95.16%`), calibrated LightGBM cuts mean recommended tips by more than half (`0.0027` vs `0.0068 Gwei`) and improves high-congestion coverage (`95.26%` vs `94.02%`) because it conditions on real-time block fullness and base-fee momentum rather than lagging 300-block history.
- **Why the gap vs Baseline A (`0.0027` vs `0.9686 Gwei`) is so large**: Two distinct effects combine here and should be interpreted carefully:
  1. **Proxy definition**: The `p10` proxy targets the 10th percentile of positive tips across a 3-block minimum (`median p10_tip` in this low-fee 2026 period was `0.001 Gwei`), whereas Baseline A averages the 75th percentile (`median p75_tip` was `0.9469 Gwei`) of single blocks—which is heavily pulled up by standard `1–2 Gwei` wallet defaults and MEV tips.
  2. **Over-coverage**: Baseline A achieves `99.99%` coverage on the `p10` proxy—far above the requested `95%`—illustrating why uncalibrated wallet presets overpay dramatically in low-congestion markets. On the stricter `p25` proxy (`k=3, p=0.95`), `lgbm_calibrated` recommends `0.0358 Gwei` (`93.94%` coverage) vs `baseline_b_empirical` at `0.0474 Gwei` (`94.38%` coverage).

Six diagnostic plots are generated under `artifacts/ethereum/plots/` (`calibration_curve.png`, `model_vs_baseline.png`, `high_congestion.png`, `predicted_vs_actual.png`, `fee_distribution.png`, `congestion_over_time.png`).

---

## 12. Dashboard and API

### FastAPI Service (`backend/app/`)

The backend ([backend/app/main.py](backend/app/main.py), [routes.py](backend/app/api/routes.py), [estimator.py](backend/app/services/estimator.py)) loads `artifacts/ethereum/registry.json`, the primary LightGBM `.txt` models, `evaluation_summary.json`, and the latest 256 blocks of `ethereum_block_features.parquet` on startup.

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Service index with endpoint links and dev UI URL |
| `/health` | `GET` | Reports `status`, `models_loaded`, `model_version`, `active_chains`, `planned_chains` |
| `/recommend` | `POST` | Returns calibrated priority fee, EIP-1559 base fee, max fee, asset cost, and calibration metadata |
| `/overview` | `GET` | Returns real held-out test metrics, replay tables, and last 200 blocks of congestion history |

**Error & Missing-Model Behavior**:

- **HTTP `503`**: Returned by `/recommend` and `/overview` if trained model artifacts are missing (TipBound never fabricates predictions).
- **HTTP `501`**: Returned if a planned chain (`bitcoin`, `tron`) is requested.
- **HTTP `422`**: Returned by Pydantic validation ([recommend.py](backend/app/schemas/recommend.py)) for unsupported assets/horizons/probabilities, `gas_used > gas_limit`, or non-finite (`NaN`/`Inf`) `feature_overrides`.

#### Example `curl` Requests

```bash
# 1. Health check
curl -s http://127.0.0.1:8000/health | python3 -m json.tool

# 2. Calibrated recommendation using the latest extracted block context
curl -s -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "chain": "ethereum",
    "asset": "USDT",
    "confirmation_horizon": 3,
    "desired_probability": 0.95
  }' | python3 -m json.tool

# 3. Custom EIP-1559 block state override (e.g., full 30M-gas block at 20 Gwei base fee)
curl -s -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "chain": "ethereum",
    "asset": "ETH",
    "confirmation_horizon": 1,
    "desired_probability": 0.95,
    "recent_network_features": {
      "base_fee_per_gas_wei": 20000000000,
      "gas_used": 30000000,
      "gas_limit": 30000000
    }
  }' | python3 -m json.tool
```

### React + Vite Dashboard (`frontend/`)

A plain-JavaScript React dashboard ([frontend/src/App.jsx](frontend/src/App.jsx)) proxying `/api` to `http://127.0.0.1:8000`:

- **Parameter Controls**: Segmented selectors for Asset (`ETH`, `USDT`, `USDC`), Confirmation Window (`1`, `3`, `10` blocks), and Inclusion Confidence (`50%`, `90%`, `95%`), plus network status indicator.
- **Live Fee Readout**: Adaptive-precision Gwei + exact Wei priority fee, deterministic next base fee, worst-case `maxFeePerGas`, asset-specific ETH cost, and held-out calibration verification bar.
- **Recent Network Conditions**: Hoverable 200-block SVG sparklines for Base Fee (Gwei) and Block Utilization (%).
- **Backtest Comparison Table**: Live-filtered held-out test metrics comparing calibrated TipBound against standard wallet heuristics and rolling empirical quantiles for the selected `(k, p)` configuration.

---

## 13. Ethereum Stablecoin Support

Native `ETH`, `USDT` (ERC-20), and `USDC` (ERC-20) compete in the **same Ethereum L1 gas auction**: block inclusion depends on the priority fee per unit of gas, not on the token being transferred. TipBound therefore serves all three assets from **one shared Ethereum priority-fee model family** rather than training redundant per-token models.

Asset differences enter strictly through **gas consumption** (`gas_used`):

$$\text{estimated\_total\_cost\_wei} = \text{estimated\_gas\_used} \times (B_{t+1} + \tilde{\tau}_{\text{wei}})$$

Contract addresses are verified against official issuer documentation ([docs/STABLECOINS.md](docs/STABLECOINS.md)) and filtered in lowercase—never by token symbol alone. On-chain measurements from `scripts/extract_token_transfers.py --days 7` (`2026-12-05` to `2026-12-12` UTC, saved in [data/manifests/ethereum_asset_gas_summary.json](data/manifests/ethereum_asset_gas_summary.json)):

| Asset | Standard | Verified Mainnet Contract Address | Measured Sample Txs (7d) | Median (`p50`) Gas | `p90` Gas |
|---|---|---|---:|---:|---:|
| **ETH** | Native | `N/A` | 4,766,079 | `21,000` | `21,000` |
| **USDT** | ERC-20 | `0xdac17f958d2ee523a2206206994597c13d831ec7` | 2,365,104 | `46,109` | `63,209` |
| **USDC** | ERC-20 | `0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48` | 1,173,863 | `45,160` | `62,260` |

---

## 14. Repository Structure

- **`src/chainfee/`**: Core Python library (`pyproject.toml` editable package).
  - `config.py`, `chains.py`: Environment/YAML config loaders and multi-chain `FeeEstimator` interfaces (`ETH`/`USDT`/`USDC` active; `bitcoin`/`tron` planned).
  - `data/`: Budget-guarded BigQuery client (`bq.py`), live schema resolver (`schema.py`), SQL renderer (`sql.py`), monthly resumable extractor (`extract.py`), nullable-Int64 Parquet loader (`io.py`), and stablecoin gas module (`token_transfers.py`).
  - `features/`: Exact integer EIP-1559 math (`eip1559.py`) and 89-feature causal pipeline (`build.py`).
  - `labels/`: Forward-min proxy label construction (`targets.py`).
  - `models/`: Purged chronological splits (`splits.py`), dataset assembly (`dataset.py`), LightGBM quantile training & grid search (`quantile.py`), and Baselines A & B (`baselines.py`).
  - `calibration/`: One-sided split-conformal calibration (`conformal.py`).
  - `evaluation/` & `simulation/`: Metrics (`metrics.py`) and leakage-checked historical replay simulator (`replay.py`).
- **`sql/ethereum/`**: Committed, parameterized, partition-pruned BigQuery SQL templates (`inspect_schema.sql`, `extract_block_features.sql`, `extract_token_transfers.sql`).
- **`scripts/`**: Executable CLI entry points for every pipeline stage (`check_gcp.py`, `inspect_ethereum_schema.py`, `extract_ethereum.py`, `extract_token_transfers.py`, `validate_ethereum_data.py`, `train_models.py`, `evaluate_models.py`).
- **`backend/`**: FastAPI service (`app/main.py`, `app/api/routes.py`, `app/schemas/recommend.py`, `app/services/estimator.py`) and API tests (`tests/test_api.py`).
- **`frontend/`**: Plain-JavaScript React + Vite dashboard (`index.html`, `vite.config.js`, `src/App.jsx`, `src/styles.css`).
- **`configs/`**: Pipeline hyperparameters, horizons, quantiles, split fractions, and baseline windows (`ethereum.yaml`).
- **`data/manifests/`**: Committed JSON manifests with SHA-256 hashes, BigQuery job IDs, and bytes billed (raw/processed Parquet files are gitignored).
- **`docs/`**: Generated live schema ([DATA_SCHEMA.md](docs/DATA_SCHEMA.md)), data quality report ([DATA_QUALITY_REPORT.md](docs/DATA_QUALITY_REPORT.md)), and stablecoin notes ([STABLECOINS.md](docs/STABLECOINS.md)).
- **`tests/`**: Unit tests covering EIP-1559 arithmetic, feature causality, target construction, split purge gaps, conformal ranks, SQL rendering, and token cost calculation.

---

## 15. Installation and Reproduction

### Prerequisites

- Linux/macOS with **Python 3.11+** (verified on Python `3.12.3`) and **Node.js 18+** (verified on `v22.23.4`).
- **Google Cloud CLI (`gcloud`)** and a GCP project with the BigQuery API enabled.
- **BigQuery billing / free-tier note**: Google Cloud BigQuery provides a **1 TiB/month free query tier** (including BigQuery Sandbox projects without an attached billing account). The full 6-month Ethereum extraction processes ~9.26 GB (<1% of the monthly free tier), and the optional 7-day token gas query processes ~18.5 GB.

### Step-by-Step Execution

```bash
# 1. Configure environment (never commit .env)
cp .env.example .env
# Edit .env and set GCP_PROJECT_ID=<your-gcp-project-id>

# 2. Authenticate Application Default Credentials
gcloud config set project <your-gcp-project-id>
gcloud auth application-default login

# 3. Install Python & Node dependencies
make setup
```

Run the pipeline stages in order:

| Command | Action | Expected Output |
|---|---|---|
| `make check-gcp` | Verifies ADC, project, dataset location (`US`), and dry-run permission | `OK: dataset ... reachable; location=US` and `OK: dry-run permitted` |
| `make inspect-schema` | Inspects live BigQuery schema and latest block | Writes [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md) and `artifacts/ethereum/live_schema.json` |
| `make dry-run` | Estimates bytes processed for all monthly chunks without billing | Prints per-month and total GiB estimate (~16.2 GiB for 6 months) |
| `make extract` | Extracts monthly Parquet chunks + combined file + manifest | Downloads ~1.31M blocks to `data/processed/ethereum_block_features.parquet` |
| `make validate-data` | Runs 19 data-quality and EIP-1559 checks | `0 FAIL, 0 WARN`; writes [docs/DATA_QUALITY_REPORT.md](docs/DATA_QUALITY_REPORT.md) |
| `make train` | Runs validation grid search, trains 18 LightGBM models, fits conformal calibration | Writes models, `.npy` calibration scores, `predictions.parquet`, and `registry.json` |
| `make evaluate` | Evaluates held-out test split, baselines, replay simulator, and plots | Writes [EVALUATION.md](EVALUATION.md), `evaluation_summary.json`, and 6 PNG plots |
| `make test` | Runs full Python unit + API test suite | `29 passed` |
| `make serve` | Starts FastAPI backend on `http://127.0.0.1:8000` (Swagger at `/docs`) | `Application startup complete.` |
| `make frontend` | Starts Vite/React dev server on `http://localhost:5173` | Interactive dashboard connected to `/api` |

Optional stablecoin gas-usage extraction (dry run first):

```bash
.venv/bin/python scripts/extract_token_transfers.py --days 7 --dry-run
.venv/bin/python scripts/extract_token_transfers.py --days 7
```

---

## 16. Engineering Considerations

- **CPU-only & memory-bounded**: Designed for a 16 GB RAM CPU laptop (no GPU/CUDA or deep-learning frameworks). Raw transactions are aggregated inside BigQuery; local memory holds only per-block summaries (`1.31M` rows × `89` `float32` features ≈ `467 MB`).
- **Reproducibility**: Fixed seed (`42`), LightGBM `deterministic=True`, pinned `requirements.txt` and `requirements.lock.txt`, and SHA-256 dataset/SQL hashes recorded in `ethereum_extraction_manifest.json` and `registry.json`.
- **Artifact & secret hygiene**: `.env`, `data/raw/`, `data/processed/`, `artifacts/`, `.venv/`, and `node_modules/` are gitignored; manifests and reports stay version-controlled.
- **Security**: No hardcoded credentials or service-account keys; parameterized BigQuery queries with allowlisted schema resolution; CORS restricted to `localhost:5173` / `127.0.0.1:5173` (`GET`/`POST` only); Pydantic bounds checks (`gas_used <= gas_limit`, finite overrides); no `pickle`, `eval`, or `shell=True`.

---

## 17. Limitations and Future Work

### Current Limitations

1. **Confirmed-block proxy**: BigQuery confirmed tables do not observe the historical mempool or unconfirmed transactions.
2. **Private order flow & builders**: MEV bundles, private RPCs, and block-builder policies are unobservable in confirmed aggregates and can alter real inclusion outcomes.
3. **Non-stationarity**: Ethereum fee regimes shift over time, violating conformal exchangeability assumptions during abrupt spikes; ongoing re-calibration or adaptive conformal inference (ACI) would be needed for production deployment.
4. **Static snapshot inference**: The local FastAPI service scores against the latest extracted Parquet block (or caller-supplied `recent_network_features`) rather than streaming live JSON-RPC blocks.

### Implemented vs. Planned Multi-Chain Support

| Chain | Assets | Fee Mechanism | Status |
|---|---|---|---|
| **Ethereum** | `ETH`, `USDT` (ERC-20), `USDC` (ERC-20) | EIP-1559 (`Gwei` base fee + priority fee) | **Implemented** |
| **Bitcoin** | `BTC` | Weight-based fee rate (`sat/vB`) | Planned (`HTTP 501`) |
| **Tron** | `TRX`, `USDT` (TRC-20) | Bandwidth & energy resource model (`sun`) | Planned (`HTTP 501`) |

---

## 18. Technical Interview Guide

- **Why quantile regression instead of mean/MSE regression?**
  Priority-fee distributions are heavily right-skewed with extreme MEV outliers. MSE predicts the conditional mean, which gives no control over inclusion probability and is pulled upward by outliers. Quantile regression directly estimates the $p$-th conditional quantile aligned with a target inclusion SLA.
- **Why LightGBM instead of a neural network?**
  Tabular rolling-window block statistics with missing values (`NaN` on empty blocks) are well-suited to histogram-based GBDTs. LightGBM trains deterministically on 787K rows in seconds on CPU, handles `NaN` natively, and provides fast, inspectable inference without GPU overhead.
- **Why add split-conformal calibration on top of quantile regression?**
  Finite-sample quantile models routinely over- or under-cover under regime shift. Computing signed residuals $y_i - \hat{q}(x_i)$ on an independent chronological calibration split adjusts the prediction threshold to match the nominal probability (`97.28% → 95.00%` on `k=3, p=0.95` while cutting mean tip from `0.0040` to `0.0027 Gwei`).
- **Why not predict Ethereum base fees with ML?**
  The next block's base fee is governed by the deterministic EIP-1559 protocol formula. Implementing it in exact integer Wei arithmetic achieves 100% accuracy (`1,312,759 / 1,312,759` exact matches) with zero model variance.
- **How did you prevent data leakage?**
  Four layers: (1) contiguous block reindexing with strictly trailing causal features, (2) chronological `60/10/15/15` splits with 64-block purge gaps (`> max horizon` and `> max rolling window`), (3) automated future-perturbation unit tests, and (4) prefix-truncation replay verification (`5/5` matched).
- **What does empirical coverage mean here?**
  The proportion of unseen test-split submission points where the recommended tip was $\ge \text{target}(t, k)$, i.e., high enough to clear the historical `p10` (or `p25`) positive-tip proxy in at least one of the next $k$ confirmed blocks.
- **Why is the label only a proxy?**
  Confirmed blocks omit rejected/pending mempool transactions, private MEV bundles, and builder inclusion rules; a transaction paying the `p10` confirmed tip is not guaranteed to be included by every builder.
- **How would you extend this to Bitcoin?**
  Implement a separate `BitcoinFeeEstimator` behind `src/chainfee/chains.py` using `sat/vB` fee rates instead of EIP-1559 base+tip fees, extract per-block virtual-size utilization and fee-rate percentiles from Bitcoin blocks/transactions, replace the deterministic EIP-1559 step (Bitcoin has no base fee), and train independent `sat/vB` quantile + conformal models across Bitcoin block horizons.
