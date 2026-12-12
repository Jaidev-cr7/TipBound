# Adaptive Conformal Calibration — Historical Walk-Forward Evaluation

Generated at `2026-12-12T16:31:31.393012+00:00` using frozen model version `eth-20261212-3e083bb1` (no retraining). Original static held-out benchmark remains preserved in [EVALUATION.md](../EVALUATION.md).

- **Walk-forward window (held-out test split)**: blocks `26,414,730`–`26,611,616` (2026-11-14 17:30:59+00:00 to 2026-12-12 03:59:59+00:00)
- **ACI step size (`eta`)**: `0.05`
- **Numerical safety bounds**: `[-6.0, 6.0]` (log-Wei space)
- **Delayed maturation rule**: outcome for block `t` matures strictly at block `t + k` (zero future leakage)

> **Proxy Limitation**: Walk-forward online labels use the confirmed-block inclusion-threshold proxy (`p10`/`p25` of positive tips). ACI adapts to drift in that observed proxy and does not observe pending mempool state or private order flow.

## Primary Proxy (`p10`) — Static vs Adaptive Conformal Comparison

| Horizon | Nominal p | Policy | Coverage | Gap | Pinball (log) | Mean Tip (Gwei) | Rolling Cov Min (1k) | Top-5% Congested Cov |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.50 | `lgbm_raw` | 0.5767 | +0.0767 | 1.40793 | 0.0013 | 0.4390 | 0.5849 |
| 1 | 0.50 | `lgbm_static_conformal` | 0.5236 | +0.0236 | 1.37696 | 0.0007 | 0.3630 | 0.5001 |
| 1 | 0.50 | `lgbm_adaptive_conformal` | 0.5000 | +0.0000 | 1.35732 | 0.0007 | 0.4500 | 0.4946 |
| 1 | 0.50 | `baseline_b_empirical` | 0.5231 | +0.0231 | 1.40632 | 0.0003 | 0.4304 | 0.4890 |
| 1 | 0.50 | `baseline_a_wallet_p25` | 0.9516 | +0.4516 | 2.60019 | 0.0538 | 0.9040 | 0.9633 |
| 1 | 0.90 | `lgbm_raw` | 0.9416 | +0.0416 | 0.52908 | 0.0233 | 0.8810 | 0.9212 |
| 1 | 0.90 | `lgbm_static_conformal` | 0.8832 | -0.0168 | 0.51799 | 0.0106 | 0.7980 | 0.8466 |
| 1 | 0.90 | `lgbm_adaptive_conformal` | 0.9000 | +0.0000 | 0.51295 | 0.0153 | 0.8640 | 0.8921 |
| 1 | 0.90 | `baseline_b_empirical` | 0.9001 | +0.0001 | 0.53989 | 0.0162 | 0.8360 | 0.8825 |
| 1 | 0.90 | `baseline_a_wallet_p50` | 0.9901 | +0.0901 | 0.71773 | 0.2358 | 0.9559 | 0.9931 |
| 1 | 0.95 | `lgbm_raw` | 0.9662 | +0.0162 | 0.30237 | 0.0431 | 0.9190 | 0.9563 |
| 1 | 0.95 | `lgbm_static_conformal` | 0.9357 | -0.0143 | 0.30092 | 0.0221 | 0.8500 | 0.9076 |
| 1 | 0.95 | `lgbm_adaptive_conformal` | 0.9500 | +0.0000 | 0.29718 | 0.0328 | 0.9180 | 0.9437 |
| 1 | 0.95 | `baseline_b_empirical` | 0.9470 | -0.0030 | 0.31100 | 0.0353 | 0.9009 | 0.9396 |
| 1 | 0.95 | `baseline_a_wallet_p75` | 0.9985 | +0.0485 | 0.44391 | 0.9686 | 0.9880 | 0.9995 |
| 3 | 0.50 | `lgbm_raw` | 0.6318 | +0.1318 | 0.78091 | 0.0001 | 0.0700 | 0.5866 |
| 3 | 0.50 | `lgbm_static_conformal` | 0.5435 | +0.0435 | 0.76435 | 0.0001 | 0.0510 | 0.4931 |
| 3 | 0.50 | `lgbm_adaptive_conformal` | 0.5002 | +0.0002 | 0.70040 | 0.0001 | 0.4060 | 0.5007 |
| 3 | 0.50 | `baseline_b_empirical` | 0.5692 | +0.0692 | 0.63552 | 0.0000 | 0.3330 | 0.4810 |
| 3 | 0.50 | `baseline_a_wallet_p25` | 0.9971 | +0.4971 | 3.83479 | 0.0538 | 0.9690 | 0.9983 |
| 3 | 0.90 | `lgbm_raw` | 0.9387 | +0.0387 | 0.47734 | 0.0020 | 0.8290 | 0.9435 |
| 3 | 0.90 | `lgbm_static_conformal` | 0.9101 | +0.0101 | 0.46109 | 0.0010 | 0.7330 | 0.8967 |
| 3 | 0.90 | `lgbm_adaptive_conformal` | 0.9001 | +0.0001 | 0.44803 | 0.0011 | 0.8380 | 0.8942 |
| 3 | 0.90 | `baseline_b_empirical` | 0.9054 | +0.0054 | 0.47522 | 0.0014 | 0.8360 | 0.8784 |
| 3 | 0.90 | `baseline_a_wallet_p50` | 0.9991 | +0.0991 | 0.96586 | 0.2357 | 0.9770 | 0.9997 |
| 3 | 0.95 | `lgbm_raw` | 0.9728 | +0.0228 | 0.27954 | 0.0040 | 0.9020 | 0.9716 |
| 3 | 0.95 | `lgbm_static_conformal` | 0.9500 | +0.0000 | 0.27539 | 0.0027 | 0.8360 | 0.9526 |
| 3 | 0.95 | `lgbm_adaptive_conformal` | 0.9501 | +0.0001 | 0.26990 | 0.0026 | 0.8970 | 0.9471 |
| 3 | 0.95 | `baseline_b_empirical` | 0.9516 | +0.0016 | 0.28633 | 0.0068 | 0.9050 | 0.9402 |
| 3 | 0.95 | `baseline_a_wallet_p75` | 0.9999 | +0.0499 | 0.57167 | 0.9686 | 0.9960 | 0.9999 |
| 10 | 0.50 | `lgbm_raw` | 0.5816 | +0.0816 | 0.51896 | 0.0000 | 0.0770 | 0.7529 |
| 10 | 0.50 | `lgbm_static_conformal` | 0.5153 | +0.0153 | 0.51616 | 0.0000 | 0.0580 | 0.6472 |
| 10 | 0.50 | `lgbm_adaptive_conformal` | 0.5001 | +0.0001 | 0.49606 | 0.0000 | 0.4150 | 0.4968 |
| 10 | 0.50 | `baseline_b_empirical` | 0.7733 | +0.2733 | 0.38008 | 0.0000 | 0.3570 | 0.6587 |
| 10 | 0.50 | `baseline_a_wallet_p25` | 0.9993 | +0.4993 | 4.45831 | 0.0538 | 0.9830 | 1.0000 |
| 10 | 0.90 | `lgbm_raw` | 0.8989 | -0.0011 | 0.28745 | 0.0001 | 0.1500 | 0.9390 |
| 10 | 0.90 | `lgbm_static_conformal` | 0.9158 | +0.0158 | 0.28817 | 0.0001 | 0.1520 | 0.9535 |
| 10 | 0.90 | `lgbm_adaptive_conformal` | 0.9003 | +0.0003 | 0.22714 | 0.0001 | 0.7890 | 0.8962 |
| 10 | 0.90 | `baseline_b_empirical` | 0.9116 | +0.0116 | 0.16762 | 0.0000 | 0.7400 | 0.8637 |
| 10 | 0.90 | `baseline_a_wallet_p50` | 0.9997 | +0.0997 | 1.09066 | 0.2357 | 0.9890 | 1.0000 |
| 10 | 0.95 | `lgbm_raw` | 0.9423 | -0.0077 | 0.17381 | 0.0002 | 0.1960 | 0.9758 |
| 10 | 0.95 | `lgbm_static_conformal` | 0.9591 | +0.0091 | 0.17437 | 0.0003 | 0.2130 | 0.9826 |
| 10 | 0.95 | `lgbm_adaptive_conformal` | 0.9506 | +0.0006 | 0.14230 | 0.0003 | 0.8490 | 0.9470 |
| 10 | 0.95 | `baseline_b_empirical` | 0.9458 | -0.0042 | 0.12495 | 0.0004 | 0.8020 | 0.9143 |
| 10 | 0.95 | `baseline_a_wallet_p75` | 1.0000 | +0.0500 | 0.63413 | 0.9686 | 0.9990 | 1.0000 |

## Step-Size & Bounds Sensitivity (`p10`, `k=3`, `p=0.95`)

| `eta` | Bounds Active | Clips | Coverage | Pinball (log) | Mean Tip (Gwei) | Top-5% Congested Cov |
|---:|---|---:|---:|---:|---:|---:|
| 0.02 | True | 0 | 0.9504 | 0.27102 | 0.0024 | 0.9471 |
| 0.05 | True | 0 | 0.9501 | 0.26990 | 0.0026 | 0.9471 |
| 0.05 | False | 0 | 0.9501 | 0.26990 | 0.0026 | 0.9471 |
| 0.10 | True | 0 | 0.9500 | 0.26889 | 0.0030 | 0.9487 |

## Alternative Proxy (`p25`) — Static vs Adaptive Conformal

| Horizon | Nominal p | Policy | Coverage | Gap | Pinball (log) | Mean Tip (Gwei) | Top-5% Congested Cov |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 0.50 | `lgbm_static_conformal` | 0.5010 | +0.0010 | 0.80270 | 0.0224 | 0.4428 |
| 1 | 0.50 | `lgbm_adaptive_conformal` | 0.5000 | -0.0000 | 0.79837 | 0.0254 | 0.5048 |
| 1 | 0.50 | `baseline_b_empirical` | 0.5192 | +0.0192 | 0.83759 | 0.0223 | 0.4740 |
| 1 | 0.90 | `lgbm_static_conformal` | 0.8704 | -0.0296 | 0.30554 | 0.0682 | 0.7464 |
| 1 | 0.90 | `lgbm_adaptive_conformal` | 0.9000 | +0.0000 | 0.29969 | 0.0921 | 0.8960 |
| 1 | 0.90 | `baseline_b_empirical` | 0.8977 | -0.0023 | 0.31877 | 0.0888 | 0.8635 |
| 1 | 0.95 | `lgbm_static_conformal` | 0.9276 | -0.0224 | 0.18879 | 0.1047 | 0.8508 |
| 1 | 0.95 | `lgbm_adaptive_conformal` | 0.9500 | +0.0000 | 0.18307 | 0.1476 | 0.9464 |
| 1 | 0.95 | `baseline_b_empirical` | 0.9478 | -0.0022 | 0.19187 | 0.1397 | 0.9290 |
| 3 | 0.50 | `lgbm_static_conformal` | 0.5201 | +0.0201 | 1.03783 | 0.0067 | 0.5385 |
| 3 | 0.50 | `lgbm_adaptive_conformal` | 0.4999 | -0.0001 | 1.03624 | 0.0062 | 0.4986 |
| 3 | 0.50 | `baseline_b_empirical` | 0.5539 | +0.0539 | 1.04351 | 0.0045 | 0.4786 |
| 3 | 0.90 | `lgbm_static_conformal` | 0.8812 | -0.0188 | 0.32035 | 0.0265 | 0.8372 |
| 3 | 0.90 | `lgbm_adaptive_conformal` | 0.9000 | -0.0000 | 0.31664 | 0.0330 | 0.9008 |
| 3 | 0.90 | `baseline_b_empirical` | 0.8982 | -0.0018 | 0.34174 | 0.0327 | 0.8525 |
| 3 | 0.95 | `lgbm_static_conformal` | 0.9394 | -0.0106 | 0.17370 | 0.0358 | 0.9018 |
| 3 | 0.95 | `lgbm_adaptive_conformal` | 0.9500 | -0.0000 | 0.17211 | 0.0439 | 0.9508 |
| 3 | 0.95 | `baseline_b_empirical` | 0.9438 | -0.0062 | 0.18867 | 0.0474 | 0.9155 |
| 10 | 0.50 | `lgbm_static_conformal` | 0.4759 | -0.0241 | 1.15950 | 0.0007 | 0.5675 |
| 10 | 0.50 | `lgbm_adaptive_conformal` | 0.4999 | -0.0001 | 1.15642 | 0.0010 | 0.5170 |
| 10 | 0.50 | `baseline_b_empirical` | 0.5341 | +0.0341 | 1.18011 | 0.0005 | 0.4961 |
| 10 | 0.90 | `lgbm_static_conformal` | 0.8970 | -0.0030 | 0.41020 | 0.0077 | 0.9048 |
| 10 | 0.90 | `lgbm_adaptive_conformal` | 0.9000 | +0.0000 | 0.41436 | 0.0092 | 0.8972 |
| 10 | 0.90 | `baseline_b_empirical` | 0.9037 | +0.0037 | 0.42109 | 0.0066 | 0.8488 |
| 10 | 0.95 | `lgbm_static_conformal` | 0.9515 | +0.0015 | 0.22377 | 0.0116 | 0.9473 |
| 10 | 0.95 | `lgbm_adaptive_conformal` | 0.9500 | -0.0000 | 0.22535 | 0.0142 | 0.9512 |
| 10 | 0.95 | `baseline_b_empirical` | 0.9448 | -0.0052 | 0.23559 | 0.0123 | 0.9089 |

## Generated Plots

- `artifacts/ethereum/plots/aci_static_vs_adaptive_coverage.png`
- `artifacts/ethereum/plots/aci_rolling_miscoverage.png`
- `artifacts/ethereum/plots/aci_correction_over_time.png`
- `artifacts/ethereum/plots/aci_mean_fee_comparison.png`
- `artifacts/ethereum/plots/aci_high_congestion_comparison.png`
