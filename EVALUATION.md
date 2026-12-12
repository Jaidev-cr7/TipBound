# TipBound — Model Evaluation Report

Generated at `2026-12-12T15:28:48.515751+00:00` for model version `eth-20261212-3e083bb1`.
Held-out test split: blocks `26,414,730`–`26,611,616` (2026-11-14 17:30:59+00:00 to 2026-12-12 03:59:59+00:00).

> **Statistical Limitation**: All inclusion targets are constructed as a historical **proxy** from confirmed blockchain transactions (per-block `p10` or `p25` of positive tips). Confirmed tables do not observe the historical mempool, private order flow, or block builder policies. Empirical coverage below measures proxy threshold clearance, **not** guaranteed real-world confirmation.

## Primary Threshold Proxy (`p10` of positive tips)

| Horizon (k) | Nominal p | Policy | Coverage | Gap | Pinball (log) | Mean Tip (Gwei) | Matched-Cov Mean (Gwei) | Top-5% Congested Cov |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.50 | `lgbm_calibrated` | 0.5236 | +0.0236 | 1.37696 | 0.0007 | 0.0005 | 0.5001 |
| 1 | 0.50 | `lgbm_raw` | 0.5767 | +0.0767 | 1.40793 | 0.0013 | 0.0005 | 0.5849 |
| 1 | 0.50 | `baseline_a_wallet_p25` | 0.9516 | +0.4516 | 2.60019 | 0.0538 | 0.0004 | 0.9633 |
| 1 | 0.50 | `baseline_b_empirical` | 0.5231 | +0.0231 | 1.40632 | 0.0003 | 0.0003 | 0.4890 |
| 1 | 0.90 | `lgbm_calibrated` | 0.8832 | -0.0168 | 0.51799 | 0.0106 | 0.0129 | 0.8466 |
| 1 | 0.90 | `lgbm_raw` | 0.9416 | +0.0416 | 0.52908 | 0.0233 | 0.0129 | 0.9212 |
| 1 | 0.90 | `baseline_a_wallet_p50` | 0.9901 | +0.0901 | 0.71773 | 0.2358 | 0.0140 | 0.9931 |
| 1 | 0.90 | `baseline_b_empirical` | 0.9001 | +0.0001 | 0.53989 | 0.0162 | 0.0162 | 0.8825 |
| 1 | 0.95 | `lgbm_calibrated` | 0.9357 | -0.0143 | 0.30092 | 0.0221 | 0.0292 | 0.9076 |
| 1 | 0.95 | `lgbm_raw` | 0.9662 | +0.0162 | 0.30237 | 0.0431 | 0.0292 | 0.9563 |
| 1 | 0.95 | `baseline_a_wallet_p75` | 0.9985 | +0.0485 | 0.44391 | 0.9686 | 0.0249 | 0.9995 |
| 1 | 0.95 | `baseline_b_empirical` | 0.9470 | -0.0030 | 0.31100 | 0.0353 | 0.0377 | 0.9396 |
| 3 | 0.50 | `lgbm_calibrated` | 0.5435 | +0.0435 | 0.76435 | 0.0001 | 0.0001 | 0.4931 |
| 3 | 0.50 | `lgbm_raw` | 0.6318 | +0.1318 | 0.78091 | 0.0001 | 0.0001 | 0.5866 |
| 3 | 0.50 | `baseline_a_wallet_p25` | 0.9971 | +0.4971 | 3.83479 | 0.0538 | 0.0000 | 0.9983 |
| 3 | 0.50 | `baseline_b_empirical` | 0.5692 | +0.0692 | 0.63552 | 0.0000 | 0.0000 | 0.4810 |
| 3 | 0.90 | `lgbm_calibrated` | 0.9101 | +0.0101 | 0.46109 | 0.0010 | 0.0008 | 0.8967 |
| 3 | 0.90 | `lgbm_raw` | 0.9387 | +0.0387 | 0.47734 | 0.0020 | 0.0008 | 0.9435 |
| 3 | 0.90 | `baseline_a_wallet_p50` | 0.9991 | +0.0991 | 0.96586 | 0.2357 | 0.0005 | 0.9997 |
| 3 | 0.90 | `baseline_b_empirical` | 0.9054 | +0.0054 | 0.47522 | 0.0014 | 0.0014 | 0.8784 |
| 3 | 0.95 | `lgbm_calibrated` | 0.9500 | +0.0000 | 0.27539 | 0.0027 | 0.0027 | 0.9526 |
| 3 | 0.95 | `lgbm_raw` | 0.9728 | +0.0228 | 0.27954 | 0.0040 | 0.0027 | 0.9716 |
| 3 | 0.95 | `baseline_a_wallet_p75` | 0.9999 | +0.0499 | 0.57167 | 0.9686 | 0.0012 | 0.9999 |
| 3 | 0.95 | `baseline_b_empirical` | 0.9516 | +0.0016 | 0.28633 | 0.0068 | 0.0068 | 0.9402 |
| 10 | 0.50 | `lgbm_calibrated` | 0.5153 | +0.0153 | 0.51616 | 0.0000 | 0.0000 | 0.6472 |
| 10 | 0.50 | `lgbm_raw` | 0.5816 | +0.0816 | 0.51896 | 0.0000 | 0.0000 | 0.7529 |
| 10 | 0.50 | `baseline_a_wallet_p25` | 0.9993 | +0.4993 | 4.45831 | 0.0538 | 0.0000 | 1.0000 |
| 10 | 0.50 | `baseline_b_empirical` | 0.7733 | +0.2733 | 0.38008 | 0.0000 | 0.0000 | 0.6587 |
| 10 | 0.90 | `lgbm_calibrated` | 0.9158 | +0.0158 | 0.28817 | 0.0001 | 0.0001 | 0.9535 |
| 10 | 0.90 | `lgbm_raw` | 0.8989 | -0.0011 | 0.28745 | 0.0001 | 0.0001 | 0.9390 |
| 10 | 0.90 | `baseline_a_wallet_p50` | 0.9997 | +0.0997 | 1.09066 | 0.2357 | 0.0001 | 1.0000 |
| 10 | 0.90 | `baseline_b_empirical` | 0.9116 | +0.0116 | 0.16762 | 0.0000 | 0.0000 | 0.8637 |
| 10 | 0.95 | `lgbm_calibrated` | 0.9591 | +0.0091 | 0.17437 | 0.0003 | 0.0002 | 0.9826 |
| 10 | 0.95 | `lgbm_raw` | 0.9423 | -0.0077 | 0.17381 | 0.0002 | 0.0002 | 0.9758 |
| 10 | 0.95 | `baseline_a_wallet_p75` | 1.0000 | +0.0500 | 0.63413 | 0.9686 | 0.0001 | 1.0000 |
| 10 | 0.95 | `baseline_b_empirical` | 0.9458 | -0.0042 | 0.12495 | 0.0004 | 0.0005 | 0.9143 |

## Historical Replay Simulator (k=3, p=0.95, proxy inclusion)

| Policy | Submissions | Proxy Success | Mean Tip (Gwei) | Mean Ref Total (ETH) | Congested Success |
|---|---:|---:|---:|---:|---:|
| `lgbm_calibrated` | 196,884 | 0.9500 | 0.0027 | 0.000021 | 0.9526 |
| `lgbm_raw` | 196,884 | 0.9728 | 0.0040 | 0.000021 | 0.9716 |
| `baseline_a_wallet_p75` | 196,884 | 0.9999 | 0.9686 | 0.000041 | 0.9999 |
| `baseline_b_empirical` | 196,884 | 0.9516 | 0.0068 | 0.000021 | 0.9402 |

## Replay Leakage Verification

Strict truncation check (recomputing features from prefix `raw[:t+1]` only): **5/5** matched within `rtol=1e-3`.

## Alternative Threshold Proxy (`p25` of positive tips)

| Horizon (k) | Nominal p | Policy | Coverage | Pinball (log) | Mean Tip (Gwei) |
|---:|---:|---|---:|---:|---:|
| 1 | 0.50 | `lgbm_calibrated` | 0.5010 | 0.80270 | 0.0224 |
| 1 | 0.50 | `baseline_b_empirical` | 0.5192 | 0.83759 | 0.0223 |
| 1 | 0.90 | `lgbm_calibrated` | 0.8704 | 0.30554 | 0.0682 |
| 1 | 0.90 | `baseline_b_empirical` | 0.8977 | 0.31877 | 0.0888 |
| 1 | 0.95 | `lgbm_calibrated` | 0.9276 | 0.18879 | 0.1047 |
| 1 | 0.95 | `baseline_b_empirical` | 0.9478 | 0.19187 | 0.1397 |
| 3 | 0.50 | `lgbm_calibrated` | 0.5201 | 1.03783 | 0.0067 |
| 3 | 0.50 | `baseline_b_empirical` | 0.5539 | 1.04351 | 0.0045 |
| 3 | 0.90 | `lgbm_calibrated` | 0.8812 | 0.32035 | 0.0265 |
| 3 | 0.90 | `baseline_b_empirical` | 0.8982 | 0.34174 | 0.0327 |
| 3 | 0.95 | `lgbm_calibrated` | 0.9394 | 0.17370 | 0.0358 |
| 3 | 0.95 | `baseline_b_empirical` | 0.9438 | 0.18867 | 0.0474 |
| 10 | 0.50 | `lgbm_calibrated` | 0.4759 | 1.15950 | 0.0007 |
| 10 | 0.50 | `baseline_b_empirical` | 0.5341 | 1.18011 | 0.0005 |
| 10 | 0.90 | `lgbm_calibrated` | 0.8970 | 0.41020 | 0.0077 |
| 10 | 0.90 | `baseline_b_empirical` | 0.9037 | 0.42109 | 0.0066 |
| 10 | 0.95 | `lgbm_calibrated` | 0.9515 | 0.22377 | 0.0116 |
| 10 | 0.95 | `baseline_b_empirical` | 0.9448 | 0.23559 | 0.0123 |

## Generated Plots

- `artifacts/ethereum/plots/calibration_curve.png`
- `artifacts/ethereum/plots/model_vs_baseline.png`
- `artifacts/ethereum/plots/high_congestion.png`
- `artifacts/ethereum/plots/predicted_vs_actual.png`
- `artifacts/ethereum/plots/fee_distribution.png`
- `artifacts/ethereum/plots/congestion_over_time.png`

## Related Reports

- For prequential walk-forward evaluation of **Adaptive Conformal Calibration (ACI)** on this same held-out test split (without retraining), see [docs/ADAPTIVE_CALIBRATION_EVALUATION.md](docs/ADAPTIVE_CALIBRATION_EVALUATION.md).
