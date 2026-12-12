# TipBound — Calibrated Blockchain Transaction Fee Intelligence

Read-only blockchain analytics and machine learning system for estimating Ethereum EIP-1559 priority fees (tips) at target confirmation windows (`k ∈ {1, 3, 10}` blocks) and inclusion probabilities (`p ∈ {0.50, 0.90, 0.95}`).

Instead of relying on crude wallet heuristics that overpay during normal traffic, TipBound trains CPU-only LightGBM quantile regressors on live Google BigQuery Ethereum mainnet history and applies **one-sided split-conformal calibration** on an independent chronological calibration split.

## Key Results (Held-Out Test Split)

- **Dataset extracted**: `bigquery-public-data.goog_blockchain_ethereum_mainnet_us` (`blocks`, `receipts`, `transactions`, `token_transfers`), **1,312,760** blocks (`25,298,857`–`26,611,616`, `2026-06-12` to `2026-12-12` UTC).
- **Data quality**: **19/19** automated checks passed (`0 FAIL`, `0 WARN`); deterministic EIP-1559 next-base-fee calculation matched **1,312,759 / 1,312,759** actual next-block base fees to the exact Wei ([docs/DATA_QUALITY_REPORT.md](docs/DATA_QUALITY_REPORT.md)).
- **Held-out test split** (`blocks 26,414,730–26,611,616`, 196,884 replay submissions, `p10` proxy, `k = 3`, `p = 0.95`):

| Policy | Empirical Coverage | Gap vs 0.95 | Pinball Loss (log) | Mean Tip (Gwei) | Top-5% Congestion Coverage |
|---|---:|---:|---:|---:|---:|
| **TipBound (Calibrated)** | **95.00%** | **+0.00%** | **0.27539** | **0.0027** | **95.26%** |
| TipBound (Uncalibrated) | 97.28% | +2.28% | 0.27954 | 0.0040 | 97.16% |
| Standard Wallet Heuristic (`p75`) | 99.99% | +4.99% | 0.57167 | 0.9686 | 99.99% |
| Rolling Historical Quantile | 95.16% | +0.16% | 0.28633 | 0.0068 | 94.02% |

Full metrics across all 18 models (`p10` and `p25` proxies, `k ∈ {1, 3, 10}`, `p ∈ {0.50, 0.90, 0.95}`) and strict prefix-truncation leakage checks (`5/5` passed) are documented in [EVALUATION.md](EVALUATION.md).

## Architecture

- **BigQuery Extraction (`src/chainfee/data/`, `sql/ethereum/`)**:
  - Live schema inspection ([docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md)) — never assumes column names.
  - Partition-pruned SQL with `BIGNUMERIC` Wei arithmetic, mandatory dry runs, `maximum_bytes_billed` caps, monthly resumable Parquet chunks, atomic file writes, and SHA-256 manifests ([data/manifests/ethereum_extraction_manifest.json](data/manifests/ethereum_extraction_manifest.json)).
- **Multi-Chain Design (`src/chainfee/chains.py`)**:
  - **Ethereum (Active)**: Shared priority-fee model family across **ETH**, **USDT** (`0xdac17f958d2ee523a2206206994597c13d831ec7`), and **USDC** (`0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48`). Asset-specific gas usage is measured separately on-chain (`21,000` ETH / `46,109` USDT / `45,160` USDC median gas over 7 days; see [docs/STABLECOINS.md](docs/STABLECOINS.md)).
  - **Bitcoin (`sat/vB`)** and **Tron (`bandwidth/energy`)**: Planned behind independent chain-specific interfaces.
- **Deterministic EIP-1559 (`src/chainfee/features/eip1559.py`)**: Exact integer Wei arithmetic — never modeled with ML.
- **Causal Features & Chronological Splits (`src/chainfee/features/`, `src/chainfee/models/`)**: 89 backward-looking features verified by automated future-perturbation and prefix-truncation tests; `60/10/15/15` chronological train/validation/calibration/test splits separated by 64-block purge gaps.
- **Serving & UI (`backend/`, `frontend/`)**: FastAPI service (`GET /health`, `POST /recommend`, `GET /overview`) + React/Vite dashboard. Returns HTTP `503` if models are missing and never fabricates outputs.

## Statistical Limitations

1. **Confirmed-block proxy, not mempool ground truth**: Confirmed BigQuery tables do not observe the historical mempool. Targets use the per-block `p10` (and alternative `p25`) of positive confirmed tips: `target(t, k) = min(threshold(t+1), ..., threshold(t+k))`.
2. **Private order flow & builders**: MEV bundles, private relays, and block-builder policies affect real-world inclusion and are not observable in confirmed-block aggregates.
3. **Non-stationarity**: Split-conformal finite-sample coverage guarantees assume exchangeability; sudden regime shifts in fee markets can cause temporary under- or over-coverage, so empirical coverage is tracked on a held-out chronological test split.
4. **Read-only analytics**: No wallets, private keys, transaction signing, or broadcasting; confirmation is never guaranteed.

## Quickstart

### 1. Configure Google Cloud (Secrets-Free)
```bash
cp .env.example .env
# Set GCP_PROJECT_ID=<your-gcp-project-id> in .env (never commit .env)
gcloud auth application-default login
```

### 2. Install Dependencies
```bash
make setup
```

### 3. Run Pipeline End-to-End
```bash
make check-gcp        # verify ADC + BigQuery access
make inspect-schema   # inspect live dataset -> docs/DATA_SCHEMA.md
make dry-run          # estimate bytes processed before billing
make extract          # download monthly Parquet chunks + manifest
make validate-data    # validate dataset -> docs/DATA_QUALITY_REPORT.md
make train            # train 18 LightGBM models + conformal calibration
make evaluate         # evaluate test split + replay simulator -> EVALUATION.md
make test             # run unit & API test suite (28 tests)
```

### 4. Run Backend & Frontend
```bash
make serve            # FastAPI on http://127.0.0.1:8000 (Swagger at /docs)
make frontend         # React/Vite UI on http://localhost:5173
```

## Repository Layout

```text
TipBound/
├── backend/              # FastAPI app, schemas, inference service, API tests
├── configs/              # Pipeline YAML config (ethereum.yaml)
├── data/manifests/       # Reproducible extraction & gas-usage manifests (committed)
├── docs/                 # Live schema, data quality report, stablecoin notes
├── frontend/             # Plain-JS React + Vite dashboard
├── scripts/              # CLI entry points (inspect, extract, validate, train, evaluate)
├── sql/ethereum/         # Parameterized, partition-pruned BigQuery SQL templates
├── src/chainfee/         # Core Python package (data, features, labels, models, calibration, evaluation)
├── tests/                # Unit tests (EIP-1559, causality, splits, conformal, SQL, tokens)
├── EVALUATION.md         # Actual held-out test metrics and replay results
├── Makefile              # Reproducible workflow targets
└── requirements.txt      # Pinned CPU-only Python dependencies
```
