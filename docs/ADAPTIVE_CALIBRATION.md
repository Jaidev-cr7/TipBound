# Adaptive Conformal Calibration (ACI)

TipBound preserves its original static one-sided split-conformal calibration (`src/chainfee/calibration/conformal.py`) as the historical benchmark and adds an optional **one-sided Adaptive Conformal Inference (ACI)** layer (`src/chainfee/calibration/adaptive.py`) to track fee-market regime shifts online without retraining the LightGBM models.

## Mathematical Formulation

For a frozen LightGBM quantile predictor outputting base log-Wei quantile $\hat{q}_t$ at block $t$ for threshold percentile $q \in \{10, 25\}$, confirmation horizon $k \in \{1, 3, 10\}$, and nominal coverage probability $p \in \{0.50, 0.90, 0.95\}$:

- Target miscoverage rate: $\alpha = 1 - p$.
- Adaptive corrected prediction (in log-Wei space):
  $$\tilde{q}_t = \hat{q}_t + \delta_t \quad \Longleftrightarrow \quad \tilde{\tau}_{\text{wei}}(t) = \exp(\hat{q}_t + \delta_t)$$
- Residual score once the $k$-block horizon matures (at block $t + k$):
  $$y_t = \ln\!\big(\min(\theta_{t+1}, \dots, \theta_{t+k})\big), \qquad s_t = y_t - \hat{q}_t$$
- Miscoverage indicator:
  $$\text{err}_t = \mathbb{I}(y_t > \tilde{q}_t) \in \{0, 1\}$$
- Online correction update:
  $$\delta_{\text{next}} = \delta_{\text{current}} + \eta \cdot (\text{err}_t - \alpha)$$
  where $\eta > 0$ (`ACI_STEP_SIZE`, default `0.05`) is the adaptation step size.
  - On a **miss** ($\text{err}_t = 1$): $\delta$ increases by $+\eta(1 - \alpha) = +\eta p$, raising subsequent fee recommendations.
  - On a **hit** ($\text{err}_t = 0$): $\delta$ decreases by $-\eta\alpha$, gently tightening recommendations downward.

Each `(threshold_percentile, horizon, nominal_probability)` triple maintains an independent calibration state initialized from its static split-conformal correction $c$ in `artifacts/ethereum/registry.json`.

### Numerical Safety Bounds

Default configuration applies optional bounds `[-6.0, 6.0]` in log-Wei space (`exp(±6) ≈ [0.0025×, 403×]`) to prevent runaway divergence under pathological RPC anomalies. Walk-forward sensitivity testing in [ADAPTIVE_CALIBRATION_EVALUATION.md](ADAPTIVE_CALIBRATION_EVALUATION.md) verifies `0` clips on the held-out Ethereum test split (`p10, k=3, p=0.95`), confirming identical behavior to unbounded ACI under normal operation.

## Delayed-Outcome Maturation & Persistence

Because $y(t, k)$ depends on blocks $t+1 \dots t+k$, outcomes are **never** processed early:

1. When a live recommendation is issued at block $t$, `AdaptiveConformalManager.enqueue_prediction()` inserts a row into SQLite `pending_predictions` with `maturity_block = t + k` and a composite primary key `(threshold_percentile, horizon, nominal_probability, block_number)`.
2. As each new block $B$ is collected, `mature_predictions(B, thresholds_by_block)` selects unmatured rows with `maturity_block <= B` in ascending `(maturity_block, block_number)` order.
3. Inside a single SQLite transaction (`data/live/aci_state.db`, WAL mode, `PRAGMA synchronous=FULL`), each matured row computes $y_t$, updates `aci_states`, records an immutable `calibration_events` row (unique per config + block), and marks `matured = 1`.
4. Duplicate updates and post-restart double-counting are prevented structurally by unique constraints and transactional commits.

## Monitoring and Limitations

`GET /calibration/status` reports per-configuration static vs. adaptive corrections, matured and pending counts, rolling empirical coverage (`rolling_window=200`), rolling miscoverage trend, and a `deterioration_alert` flag when rolling coverage trails nominal by more than `8` percentage points (`deterioration_threshold=0.08`).

**Important Limitations**:
- Online labels remain constructed from the **confirmed-block inclusion-threshold proxy** (`p10`/`p25` of positive confirmed tips).
- ACI improves adaptation to drift in that observed proxy; it does **not** observe the pending mempool, private order flow, or MEV builder policies, and does **not** guarantee real-world inclusion for every individual transaction.
