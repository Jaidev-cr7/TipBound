"""One-sided Adaptive Conformal Inference (ACI) with delayed-outcome queue and SQLite persistence.

Mathematical formulation (in log-Wei space, matching LightGBM quantile models):
    Let q_t be the base quantile prediction at block t for horizon k and nominal probability p.
    Let alpha = 1 - p be the target miscoverage rate.
    The adaptive prediction is:
        q_adaptive(t) = q_t + delta_t
    Once blocks t+1 .. t+k are observed (never earlier), the realized proxy target is:
        y_t = ln(min_{j=1..k} threshold(t + j))
    with residual score s_t = y_t - q_t and miscoverage indicator:
        err_t = 1 if y_t > q_adaptive(t) else 0
    The correction updates online via:
        delta_{next} = delta_current + eta * (err_t - alpha)
    where eta > 0 is the adaptation step size.

IMPORTANT LIMITATION:
    Online labels remain constructed from the confirmed-block inclusion-threshold proxy (p10/p25
    of positive confirmed tips). ACI adapts to drift in that observed proxy; it does not observe
    the pending mempool or guarantee real-world transaction inclusion.
"""
from __future__ import annotations

import datetime as dt
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from chainfee.config import ACI_STATE_DB

UTC = dt.timezone.utc

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS aci_states (
    threshold_percentile INTEGER NOT NULL,
    horizon INTEGER NOT NULL,
    nominal_probability REAL NOT NULL,
    model_version TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    current_correction REAL NOT NULL,
    initial_static_correction REAL NOT NULL,
    step_size REAL NOT NULL,
    matured_count INTEGER NOT NULL DEFAULT 0,
    miss_count INTEGER NOT NULL DEFAULT 0,
    last_update_block INTEGER,
    last_update_ts TEXT,
    PRIMARY KEY (threshold_percentile, horizon, nominal_probability)
);

CREATE TABLE IF NOT EXISTS pending_predictions (
    threshold_percentile INTEGER NOT NULL,
    horizon INTEGER NOT NULL,
    nominal_probability REAL NOT NULL,
    block_number INTEGER NOT NULL,
    maturity_block INTEGER NOT NULL,
    raw_pred_log REAL NOT NULL,
    static_correction REAL NOT NULL,
    adaptive_correction_used REAL NOT NULL,
    final_pred_log REAL NOT NULL,
    model_version TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    matured INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (threshold_percentile, horizon, nominal_probability, block_number)
);

CREATE INDEX IF NOT EXISTS idx_pending_maturity
    ON pending_predictions(matured, maturity_block, block_number);

CREATE TABLE IF NOT EXISTS calibration_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    threshold_percentile INTEGER NOT NULL,
    horizon INTEGER NOT NULL,
    nominal_probability REAL NOT NULL,
    block_number INTEGER NOT NULL,
    maturity_block INTEGER NOT NULL,
    observed_target_log REAL NOT NULL,
    raw_pred_log REAL NOT NULL,
    correction_before REAL NOT NULL,
    correction_after REAL NOT NULL,
    residual REAL NOT NULL,
    miscoverage INTEGER NOT NULL,
    matured_at TEXT NOT NULL,
    UNIQUE (threshold_percentile, horizon, nominal_probability, block_number)
);

CREATE INDEX IF NOT EXISTS idx_events_cfg_block
    ON calibration_events(threshold_percentile, horizon, nominal_probability, id DESC);
"""


def aci_step_update(
    delta: float,
    observed_y: float,
    raw_pred: float,
    nominal_p: float,
    eta: float,
    min_correction: float | None = None,
    max_correction: float | None = None,
) -> tuple[float, int, float]:
    """Pure one-sided ACI update step.

    Returns (delta_next, miscoverage_indicator, residual_score).
    """
    if not (0.0 < nominal_p < 1.0):
        raise ValueError(f"nominal_p must be in (0, 1), got {nominal_p}")
    if eta <= 0.0:
        raise ValueError(f"eta must be > 0, got {eta}")
    alpha = 1.0 - nominal_p
    residual = float(observed_y - raw_pred)
    q_adaptive = float(raw_pred + delta)
    miscoverage = 1 if observed_y > q_adaptive else 0
    delta_next = float(delta + eta * (miscoverage - alpha))
    if min_correction is not None:
        delta_next = max(float(min_correction), delta_next)
    if max_correction is not None:
        delta_next = min(float(max_correction), delta_next)
    return delta_next, miscoverage, residual


@dataclass
class ACIState:
    threshold_percentile: int
    horizon: int
    nominal_probability: float
    model_version: str
    feature_version: str
    current_correction: float
    initial_static_correction: float
    step_size: float
    matured_count: int
    miss_count: int
    last_update_block: int | None
    last_update_ts: str | None


class AdaptiveConformalManager:
    """Transactional SQLite manager for per-configuration ACI states and delayed-outcome maturation."""

    def __init__(
        self,
        db_path: Path | str = ACI_STATE_DB,
        *,
        step_size: float = 0.05,
        rolling_window: int = 200,
        deterioration_threshold: float = 0.08,
        min_correction: float | None = -6.0,
        max_correction: float | None = 6.0,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.step_size = float(step_size)
        self.rolling_window = int(rolling_window)
        self.deterioration_threshold = float(deterioration_threshold)
        self.min_correction = min_correction
        self.max_correction = max_correction
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def ensure_state(
        self,
        *,
        threshold_percentile: int,
        horizon: int,
        nominal_probability: float,
        initial_static_correction: float,
        model_version: str,
        feature_version: str = "v1_89f",
        step_size: float | None = None,
    ) -> ACIState:
        """Initialize state from the static split-conformal correction if not already persisted."""
        eta = float(step_size if step_size is not None else self.step_size)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO aci_states (
                    threshold_percentile, horizon, nominal_probability,
                    model_version, feature_version,
                    current_correction, initial_static_correction, step_size,
                    matured_count, miss_count, last_update_block, last_update_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, NULL, NULL)
                """,
                (
                    int(threshold_percentile),
                    int(horizon),
                    float(nominal_probability),
                    str(model_version),
                    str(feature_version),
                    float(initial_static_correction),
                    float(initial_static_correction),
                    eta,
                ),
            )
            row = conn.execute(
                "SELECT * FROM aci_states WHERE threshold_percentile=? AND horizon=? AND nominal_probability=?",
                (int(threshold_percentile), int(horizon), float(nominal_probability)),
            ).fetchone()
        return ACIState(**dict(row))

    def get_state(self, threshold_percentile: int, horizon: int, nominal_probability: float) -> ACIState | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM aci_states WHERE threshold_percentile=? AND horizon=? AND nominal_probability=?",
                (int(threshold_percentile), int(horizon), float(nominal_probability)),
            ).fetchone()
        return ACIState(**dict(row)) if row else None

    def get_correction(
        self,
        *,
        threshold_percentile: int,
        horizon: int,
        nominal_probability: float,
        initial_static_correction: float,
        model_version: str,
        feature_version: str = "v1_89f",
    ) -> float:
        st = self.ensure_state(
            threshold_percentile=threshold_percentile,
            horizon=horizon,
            nominal_probability=nominal_probability,
            initial_static_correction=initial_static_correction,
            model_version=model_version,
            feature_version=feature_version,
        )
        return st.current_correction

    def enqueue_prediction(
        self,
        *,
        threshold_percentile: int,
        horizon: int,
        nominal_probability: float,
        block_number: int,
        raw_pred_log: float,
        static_correction: float,
        adaptive_correction_used: float,
        model_version: str,
        feature_version: str = "v1_89f",
    ) -> bool:
        """Record a prediction into the delayed-outcome queue (duplicate-safe per config + block)."""
        block_number = int(block_number)
        horizon = int(horizon)
        final_pred_log = float(raw_pred_log + adaptive_correction_used)
        now = dt.datetime.now(UTC).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO pending_predictions (
                    threshold_percentile, horizon, nominal_probability,
                    block_number, maturity_block,
                    raw_pred_log, static_correction, adaptive_correction_used, final_pred_log,
                    model_version, feature_version, created_at, matured
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    int(threshold_percentile),
                    horizon,
                    float(nominal_probability),
                    block_number,
                    block_number + horizon,
                    float(raw_pred_log),
                    float(static_correction),
                    float(adaptive_correction_used),
                    final_pred_log,
                    str(model_version),
                    str(feature_version),
                    now,
                ),
            )
            return cur.rowcount > 0

    def mature_predictions(
        self,
        current_block: int,
        thresholds_by_block: Mapping[int, Mapping[int, float | None]],
    ) -> list[dict[str, Any]]:
        """Mature all pending predictions whose horizon has completed (`maturity_block <= current_block`).

        Parameters
        ----------
        current_block : int
            Latest confirmed block number observed so far. Predictions with `block_number + k > current_block`
            are NEVER matured early.
        thresholds_by_block : Mapping[int, Mapping[int, float | None]]
            Map `block_number -> {threshold_percentile: threshold_wei_or_None}` for observed blocks.

        Updates are transactional and idempotent: once matured, a `(config, block_number)` pair
        cannot be processed a second time even after restart.
        """
        current_block = int(current_block)
        now = dt.datetime.now(UTC).isoformat()
        matured_events: list[dict[str, Any]] = []

        with self._connect() as conn:
            pending = conn.execute(
                """
                SELECT * FROM pending_predictions
                WHERE matured = 0 AND maturity_block <= ?
                ORDER BY maturity_block ASC, block_number ASC
                """,
                (current_block,),
            ).fetchall()

            for p_row in pending:
                pct = int(p_row["threshold_percentile"])
                k = int(p_row["horizon"])
                prob = float(p_row["nominal_probability"])
                bn = int(p_row["block_number"])
                mat_bn = int(p_row["maturity_block"])

                # Compute y(t, k) = min over observed positive thresholds in blocks t+1 .. t+k
                obs_vals = []
                for future_bn in range(bn + 1, mat_bn + 1):
                    blk_map = thresholds_by_block.get(future_bn)
                    if blk_map is not None:
                        val = blk_map.get(pct)
                        if val is not None and math.isfinite(float(val)) and float(val) > 0:
                            obs_vals.append(float(val))

                if not obs_vals:
                    # Consistent with training policy: if no block in t+1..t+k had an observed positive
                    # threshold, mark as matured without updating delta.
                    conn.execute(
                        "UPDATE pending_predictions SET matured = 1 "
                        "WHERE threshold_percentile=? AND horizon=? AND nominal_probability=? AND block_number=?",
                        (pct, k, prob, bn),
                    )
                    continue

                y_log = math.log(min(obs_vals))
                st = conn.execute(
                    "SELECT * FROM aci_states WHERE threshold_percentile=? AND horizon=? AND nominal_probability=?",
                    (pct, k, prob),
                ).fetchone()
                if st is None:
                    # Auto-initialize from the static correction stored on the pending prediction
                    conn.execute(
                        """
                        INSERT INTO aci_states (
                            threshold_percentile, horizon, nominal_probability,
                            model_version, feature_version,
                            current_correction, initial_static_correction, step_size,
                            matured_count, miss_count, last_update_block, last_update_ts
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, NULL, NULL)
                        """,
                        (
                            pct, k, prob,
                            p_row["model_version"], p_row["feature_version"],
                            float(p_row["static_correction"]), float(p_row["static_correction"]),
                            self.step_size,
                        ),
                    )
                    st = conn.execute(
                        "SELECT * FROM aci_states WHERE threshold_percentile=? AND horizon=? AND nominal_probability=?",
                        (pct, k, prob),
                    ).fetchone()

                delta_before = float(st["current_correction"])
                eta = float(st["step_size"])
                raw_pred = float(p_row["raw_pred_log"])
                used_delta = float(p_row["adaptive_correction_used"])

                # Evaluate miscoverage against the actual recommendation issued at block t (`final_pred_log`),
                # and step the current delta accordingly.
                alpha = 1.0 - prob
                residual = float(y_log - raw_pred)
                miscoverage = 1 if y_log > float(p_row["final_pred_log"]) else 0
                delta_after = float(delta_before + eta * (miscoverage - alpha))
                if self.min_correction is not None:
                    delta_after = max(float(self.min_correction), delta_after)
                if self.max_correction is not None:
                    delta_after = min(float(self.max_correction), delta_after)

                cur_ev = conn.execute(
                    """
                    INSERT OR IGNORE INTO calibration_events (
                        threshold_percentile, horizon, nominal_probability,
                        block_number, maturity_block,
                        observed_target_log, raw_pred_log,
                        correction_before, correction_after, residual, miscoverage, matured_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pct, k, prob, bn, mat_bn,
                        y_log, raw_pred,
                        delta_before, delta_after, residual, miscoverage, now,
                    ),
                )
                conn.execute(
                    "UPDATE pending_predictions SET matured = 1 "
                    "WHERE threshold_percentile=? AND horizon=? AND nominal_probability=? AND block_number=?",
                    (pct, k, prob, bn),
                )
                if cur_ev.rowcount > 0:
                    conn.execute(
                        """
                        UPDATE aci_states
                        SET current_correction = ?,
                            matured_count = matured_count + 1,
                            miss_count = miss_count + ?,
                            last_update_block = ?,
                            last_update_ts = ?
                        WHERE threshold_percentile=? AND horizon=? AND nominal_probability=?
                        """,
                        (delta_after, miscoverage, mat_bn, now, pct, k, prob),
                    )
                    matured_events.append({
                        "threshold_percentile": pct,
                        "horizon": k,
                        "nominal_probability": prob,
                        "block_number": bn,
                        "maturity_block": mat_bn,
                        "observed_target_log": y_log,
                        "correction_used": used_delta,
                        "correction_before": delta_before,
                        "correction_after": delta_after,
                        "miscoverage": miscoverage,
                    })
        return matured_events

    def monitoring_snapshot(
        self,
        threshold_percentile: int | None = None,
        horizon: int | None = None,
        nominal_probability: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return monitoring metrics (rolling coverage, trend, alerts) for persisted ACI states."""
        clauses, params = [], []
        if threshold_percentile is not None:
            clauses.append("threshold_percentile = ?")
            params.append(int(threshold_percentile))
        if horizon is not None:
            clauses.append("horizon = ?")
            params.append(int(horizon))
        if nominal_probability is not None:
            clauses.append("nominal_probability = ?")
            params.append(float(nominal_probability))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        out: list[dict[str, Any]] = []
        with self._connect() as conn:
            states = conn.execute(
                f"SELECT * FROM aci_states {where} ORDER BY threshold_percentile, horizon, nominal_probability",
                params,
            ).fetchall()
            for st in states:
                pct, k, prob = int(st["threshold_percentile"]), int(st["horizon"]), float(st["nominal_probability"])
                events = conn.execute(
                    """
                    SELECT miscoverage, correction_after, block_number
                    FROM calibration_events
                    WHERE threshold_percentile=? AND horizon=? AND nominal_probability=?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (pct, k, prob, self.rolling_window),
                ).fetchall()
                pending_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM pending_predictions "
                        "WHERE threshold_percentile=? AND horizon=? AND nominal_probability=? AND matured=0",
                        (pct, k, prob),
                    ).fetchone()[0]
                )
                matured = int(st["matured_count"])
                misses = int(st["miss_count"])
                overall_cov = (1.0 - misses / matured) if matured > 0 else None

                recent_misses = [int(e["miscoverage"]) for e in reversed(events)]
                rolling_n = len(recent_misses)
                rolling_miscov = (sum(recent_misses) / rolling_n) if rolling_n > 0 else None
                rolling_cov = (1.0 - rolling_miscov) if rolling_miscov is not None else None
                alert = bool(
                    rolling_n >= 20
                    and rolling_cov is not None
                    and (prob - rolling_cov) > self.deterioration_threshold
                )

                # Compact trend points (last 40 events) for dashboard sparkline
                trend = [
                    {"block_number": int(e["block_number"]), "miscoverage": int(e["miscoverage"]),
                     "correction": round(float(e["correction_after"]), 5)}
                    for e in reversed(events[:40])
                ]
                out.append({
                    "threshold_percentile": pct,
                    "horizon": k,
                    "nominal_probability": prob,
                    "model_version": st["model_version"],
                    "feature_version": st["feature_version"],
                    "initial_static_correction": round(float(st["initial_static_correction"]), 6),
                    "current_adaptive_correction": round(float(st["current_correction"]), 6),
                    "step_size": float(st["step_size"]),
                    "matured_observations": matured,
                    "pending_observations": pending_cnt,
                    "miss_count": misses,
                    "overall_empirical_coverage": round(overall_cov, 4) if overall_cov is not None else None,
                    "rolling_window": rolling_n,
                    "rolling_empirical_coverage": round(rolling_cov, 4) if rolling_cov is not None else None,
                    "rolling_miscoverage": round(rolling_miscov, 4) if rolling_miscov is not None else None,
                    "deterioration_alert": alert,
                    "last_update_block": st["last_update_block"],
                    "last_update_ts": st["last_update_ts"],
                    "recent_trend": trend,
                })
        return out
