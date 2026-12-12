"""Inference service: loads real LightGBM artifacts + static/adaptive conformal calibration + optional live RPC.

Supports three explicit inference modes:
  1. `live`       — uses the LiveBlockCollector rolling buffer (HTTP 503 if unavailable or stale; never serves stale data as live)
  2. `historical` — uses the latest extracted Parquet snapshot (or caller-supplied features)
  3. `explicit`   — requires caller-supplied `recent_network_features`
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from chainfee.calibration.adaptive import AdaptiveConformalManager
from chainfee.chains import ETHEREUM_ASSETS, PLANNED_CHAINS
from chainfee.config import (
    ACI_STATE_DB,
    ARTIFACT_DIR,
    PROCESSED_BLOCKS,
    LiveSettings,
    load_live_settings,
    load_pipeline_config,
)
from chainfee.data.io import load_blocks
from chainfee.data.token_transfers import estimate_transaction_cost_wei
from chainfee.features.build import build_features, prepare_blocks
from chainfee.features.eip1559 import max_base_fee_after, next_base_fee
from chainfee.live.collector import LiveBlockCollector
from chainfee.models.quantile import load_model

GWEI = 1e9
LIMITATIONS_TEXT = (
    "Read-only analytics. Predictions target a historical inclusion-threshold proxy (p10 of positive "
    "confirmed tips) rather than observed mempool inclusion. Private order flow, MEV bundles, and "
    "builder policies are not observable in confirmed-block tables; confirmation is never guaranteed."
)


class ModelUnavailableError(RuntimeError):
    pass


class LiveDataUnavailableError(RuntimeError):
    pass


def _qtag(p: float) -> str:
    return f"p{int(round(p * 100)):02d}"


class EthereumEstimatorService:
    def __init__(
        self,
        artifact_dir: Path = ARTIFACT_DIR,
        data_path: Path = PROCESSED_BLOCKS,
        live_settings: LiveSettings | None = None,
        collector: LiveBlockCollector | None = None,
        aci_manager: AdaptiveConformalManager | None = None,
    ):
        self.artifact_dir = artifact_dir
        self.data_path = data_path
        self.live_settings = live_settings or load_live_settings()
        self.collector = collector
        self.aci_manager = aci_manager
        self.registry: dict | None = None
        self.evaluation: dict | None = None
        self.aci_walkforward: dict | None = None
        self.models: dict[tuple[int, float], object] = {}
        self._latest_row: dict | None = None
        self._latest_features: dict[str, float] | None = None
        self.reload()

    def reload(self) -> None:
        reg_path = self.artifact_dir / "registry.json"
        if not reg_path.exists():
            self.registry = None
            self.models = {}
            return
        self.registry = json.loads(reg_path.read_text())
        pct = str(self.registry["primary_threshold_percentile"])
        self.models = {}
        for m in self.registry["by_percentile"][pct]["models"].values():
            mpath = self.artifact_dir / m["file"]
            if mpath.exists():
                self.models[(int(m["horizon"]), float(m["quantile"]))] = load_model(mpath)

        ev_path = self.artifact_dir / "evaluation_summary.json"
        self.evaluation = json.loads(ev_path.read_text()) if ev_path.exists() else None

        wf_path = self.artifact_dir / "aci_walkforward_summary.json"
        self.aci_walkforward = json.loads(wf_path.read_text()) if wf_path.exists() else None

        self._load_latest_context()
        self._sync_aci_states()

    def _sync_aci_states(self) -> None:
        """Ensure per-config ACI states exist in SQLite initialized from static conformal corrections."""
        if self.aci_manager is None or not self.registry:
            return
        pct = int(self.registry["primary_threshold_percentile"])
        for m in self.registry["by_percentile"][str(pct)]["models"].values():
            self.aci_manager.ensure_state(
                threshold_percentile=pct,
                horizon=int(m["horizon"]),
                nominal_probability=float(m["quantile"]),
                initial_static_correction=float(m["calibration"]["correction"]),
                model_version=self.registry["model_version"],
                feature_version=self.live_settings.feature_version,
            )

    def _load_latest_context(self) -> None:
        if not self.data_path.exists():
            return
        cfg = load_pipeline_config()
        raw = load_blocks(self.data_path).tail(256)
        b = prepare_blocks(raw)
        feats = build_features(b, windows=tuple(cfg["features"]["windows"]))
        last_b = b.iloc[-1]
        self._latest_row = {
            "block_number": int(b.index[-1]),
            "base_fee_per_gas_wei": int(last_b["base_fee_per_gas_wei"]),
            "gas_used": int(last_b["gas_used"]),
            "gas_limit": int(last_b["gas_limit"]),
        }
        self._latest_features = {c: float(feats.iloc[-1][c]) for c in feats.columns}

    def on_live_block_collected(self, block_row: dict[str, Any]) -> None:
        """Hook invoked by LiveBlockCollector after each newly collected block to mature ACI outcomes."""
        if self.aci_manager is None or self.collector is None:
            return
        recent = self.collector.store.load_recent(limit=64)
        if recent.empty:
            return
        thresholds_by_block: dict[int, dict[int, float | None]] = {}
        for _, r in recent.iterrows():
            bn = int(r["block_number"])
            thresholds_by_block[bn] = {
                10: float(r["p10_tip_wei"]) if pd.notna(r.get("p10_tip_wei")) else None,
                25: float(r["p25_tip_wei"]) if pd.notna(r.get("p25_tip_wei")) else None,
            }
        self.aci_manager.mature_predictions(int(block_row["block_number"]), thresholds_by_block)

    @property
    def is_ready(self) -> bool:
        return bool(self.registry and self.models)

    def _empirical_test_coverage(self, horizon: int, prob: float) -> float | None:
        if not self.evaluation or not self.registry:
            return None
        pct = str(self.registry["primary_threshold_percentile"])
        for m in self.evaluation.get("by_percentile", {}).get(pct, {}).get("metrics", []):
            if m["policy"] == "lgbm_calibrated" and m["horizon"] == horizon and abs(m["probability"] - prob) < 1e-6:
                return float(m["coverage"])
        return None

    def _resolve_context(
        self, mode: str, recent: dict | None
    ) -> tuple[int, int, int, dict[str, float], int | None, str, float | None]:
        """Resolve (base_fee_wei, gas_used, gas_limit, feature_map, ref_block, source_label, freshness_s)."""
        recent = recent or {}
        fcols = self.registry["features"]

        if mode == "explicit":
            bf, gu, gl = recent.get("base_fee_per_gas_wei"), recent.get("gas_used"), recent.get("gas_limit")
            if bf is None or gu is None or gl is None:
                raise ValueError(
                    "Explicit inference mode requires recent_network_features with "
                    "base_fee_per_gas_wei, gas_used, and gas_limit."
                )
            fmap = {c: np.nan for c in fcols}
            return int(bf), int(gu), int(gl), fmap, None, "explicit_features", None

        if mode == "live":
            if self.collector is None:
                raise LiveDataUnavailableError(
                    "Live inference mode is requested, but no live RPC collector is active. "
                    "Configure ETH_RPC_HTTP_URL and ENABLE_LIVE_INFERENCE=true."
                )
            if not self.collector.is_buffer_ready:
                raise LiveDataUnavailableError(
                    f"Live feature buffer is warming up ({self.collector.buffer_count}/"
                    f"{self.collector.min_ready_blocks} blocks collected)."
                )
            if self.collector.is_stale():
                age = self.collector.freshness_seconds()
                raise LiveDataUnavailableError(
                    f"Live Ethereum block data is stale (age={age:.1f}s > {self.collector.stale_after_seconds}s). "
                    "Refusing to serve stale data as a live recommendation."
                )
            ctx = self.collector.latest_context()
            if ctx is None:
                raise LiveDataUnavailableError("Live block context is unavailable.")
            row, feats = ctx
            bf = int(recent["base_fee_per_gas_wei"]) if recent.get("base_fee_per_gas_wei") is not None else int(row["base_fee_per_gas_wei"])
            gu = int(recent["gas_used"]) if recent.get("gas_used") is not None else int(row["gas_used"])
            gl = int(recent["gas_limit"]) if recent.get("gas_limit") is not None else int(row["gas_limit"])
            return bf, gu, gl, dict(feats), int(row["block_number"]), "live_rpc", self.collector.freshness_seconds()

        # Default: historical snapshot mode (preserving backward compatibility with optional caller overrides)
        bf = recent.get("base_fee_per_gas_wei")
        gu = recent.get("gas_used")
        gl = recent.get("gas_limit")
        ref_block = None
        source = "explicit_features" if (bf is not None and gu is not None and gl is not None) else "historical_snapshot"
        if bf is None or gu is None or gl is None:
            if not self._latest_row:
                raise ModelUnavailableError(
                    "recent_network_features (base_fee_per_gas_wei, gas_used, gas_limit) are required when "
                    "no local extracted block dataset is loaded."
                )
            bf = bf if bf is not None else self._latest_row["base_fee_per_gas_wei"]
            gu = gu if gu is not None else self._latest_row["gas_used"]
            gl = gl if gl is not None else self._latest_row["gas_limit"]
            ref_block = self._latest_row["block_number"]
        fmap = dict(self._latest_features) if self._latest_features else {c: np.nan for c in fcols}
        return int(bf), int(gu), int(gl), fmap, ref_block, source, None

    def recommend(
        self,
        *,
        chain: str,
        asset: str,
        horizon: int,
        probability: float,
        recent: dict | None = None,
        gas_used_override: int | None = None,
        inference_mode: str | None = None,
        use_adaptive_calibration: bool | None = None,
    ) -> dict:
        chain_l = chain.lower()
        if chain_l in PLANNED_CHAINS:
            raise NotImplementedError(f"Chain '{chain}' is planned ({PLANNED_CHAINS[chain_l]['unit']}) but not active.")
        if chain_l != "ethereum":
            raise ValueError(f"Unsupported chain '{chain}'. Active chains: ['ethereum'].")
        if not self.is_ready:
            raise ModelUnavailableError("Trained Ethereum models are not present. Run `make extract && make train`.")

        key = (int(horizon), float(probability))
        if key not in self.models:
            raise ModelUnavailableError(f"No trained model for horizon={horizon}, probability={probability}.")

        mode = (inference_mode or self.live_settings.inference_mode).lower()
        base_fee_wei, gas_used, gas_limit, fmap, ref_block, source, freshness_s = self._resolve_context(mode, recent)

        next_bf_wei = next_base_fee(base_fee_wei, gas_used, gas_limit)
        fcols = self.registry["features"]
        fmap["log_base_fee"] = float(np.log(base_fee_wei / GWEI))
        fmap["log_next_base_fee"] = float(np.log(next_bf_wei / GWEI))
        fmap["next_base_fee_change"] = float(next_bf_wei / base_fee_wei - 1.0)
        fmap["fullness"] = float(gas_used / gas_limit)
        fmap["gas_limit_m"] = float(gas_limit / 1e6)
        for k_ov, v_ov in ((recent or {}).get("feature_overrides") or {}).items():
            if k_ov in fmap:
                fmap[k_ov] = float(v_ov)

        x = np.array([[fmap.get(c, np.nan) for c in fcols]], dtype=np.float32)
        model = self.models[key]
        raw_log = float(model.predict(x)[0])

        pct = int(self.registry["primary_threshold_percentile"])
        m_meta = self.registry["by_percentile"][str(pct)]["models"][f"lgbm_k{horizon}_{_qtag(probability)}"]
        cal = m_meta["calibration"]
        static_corr = float(cal["correction"])

        use_aci = (
            bool(use_adaptive_calibration)
            if use_adaptive_calibration is not None
            else self.live_settings.enable_adaptive_calibration
        )
        applied_corr = static_corr
        cal_method = "one_sided_split_conformal"
        adaptive_corr_val: float | None = None
        adaptive_matured: int | None = None

        if use_aci and self.aci_manager is not None:
            st = self.aci_manager.ensure_state(
                threshold_percentile=pct,
                horizon=horizon,
                nominal_probability=probability,
                initial_static_correction=static_corr,
                model_version=self.registry["model_version"],
                feature_version=self.live_settings.feature_version,
            )
            applied_corr = st.current_correction
            adaptive_corr_val = st.current_correction
            adaptive_matured = st.matured_count
            cal_method = "one_sided_adaptive_conformal"
            if source == "live_rpc" and ref_block is not None:
                self.aci_manager.enqueue_prediction(
                    threshold_percentile=pct,
                    horizon=horizon,
                    nominal_probability=probability,
                    block_number=ref_block,
                    raw_pred_log=raw_log,
                    static_correction=static_corr,
                    adaptive_correction_used=applied_corr,
                    model_version=self.registry["model_version"],
                    feature_version=self.live_settings.feature_version,
                )

        cal_log = raw_log + applied_corr
        raw_tip_wei = max(1, int(round(float(np.exp(raw_log)))))
        cal_tip_wei = max(1, int(round(float(np.exp(cal_log)))))

        max_bf_wei = max_base_fee_after(next_bf_wei, horizon)
        suggested_max_fee_wei = max_bf_wei + cal_tip_wei

        cost = estimate_transaction_cost_wei(asset, next_bf_wei, cal_tip_wei, gas_used=gas_used_override)
        return {
            "chain": "ethereum",
            "asset": asset.upper(),
            "asset_contract_address": ETHEREUM_ASSETS[asset.upper()].contract_address,
            "confirmation_horizon": horizon,
            "target_probability": probability,
            "recommended_priority_fee_gwei": round(cal_tip_wei / GWEI, 6),
            "recommended_priority_fee_wei": cal_tip_wei,
            "raw_model_priority_fee_gwei": round(raw_tip_wei / GWEI, 6),
            "current_base_fee_gwei": round(base_fee_wei / GWEI, 6),
            "computed_next_base_fee_gwei": round(next_bf_wei / GWEI, 6),
            "suggested_max_fee_per_gas_gwei": round(suggested_max_fee_wei / GWEI, 6),
            "estimated_gas_used": cost["estimated_gas_used"],
            "gas_estimate_source": cost["gas_estimate_source"],
            "estimated_total_cost_eth": round(cost["estimated_total_cost_eth"], 8),
            "calibration": {
                "method": cal_method,
                "nominal_probability": float(cal["nominal"]),
                "calibration_samples": int(cal["n"]),
                "conformal_correction_log_wei": round(applied_corr, 6),
                "static_conformal_correction_log_wei": round(static_corr, 6),
                "adaptive_correction_log_wei": round(adaptive_corr_val, 6) if adaptive_corr_val is not None else None,
                "adaptive_matured_observations": adaptive_matured,
                "empirical_test_coverage": self._empirical_test_coverage(horizon, probability),
            },
            "model_version": self.registry["model_version"],
            "reference_block_number": ref_block,
            "inference_source": source,
            "data_freshness_seconds": round(freshness_s, 1) if freshness_s is not None else None,
            "limitations": LIMITATIONS_TEXT,
        }

    def live_status(self) -> dict[str, Any]:
        if self.collector is None:
            return {
                "enabled": self.live_settings.enable_live_inference,
                "rpc_configured": bool(self.live_settings.rpc_http_url),
                "rpc_connected": False,
                "transport_mode": "disabled",
                "latest_block": None,
                "last_collected_at": None,
                "buffer_size": 0,
                "buffer_capacity": self.live_settings.block_buffer_size,
                "min_ready_blocks": self.live_settings.min_ready_blocks,
                "buffer_ready": False,
                "data_freshness_seconds": None,
                "stale": True,
                "stale_after_seconds": self.live_settings.stale_after_seconds,
                "active_inference_source": self.live_settings.inference_mode,
                "adaptive_calibration_enabled": self.live_settings.enable_adaptive_calibration,
                "consecutive_errors": 0,
                "last_error": None,
            }
        st = self.collector.status(active_mode=self.live_settings.inference_mode)
        st["enabled"] = self.live_settings.enable_live_inference
        st["rpc_configured"] = bool(self.live_settings.rpc_http_url)
        st["adaptive_calibration_enabled"] = self.live_settings.enable_adaptive_calibration
        return st

    def live_metrics(self) -> dict[str, Any]:
        if self.collector is None:
            raise LiveDataUnavailableError("Live RPC collector is not enabled.")
        if self.collector.is_stale():
            raise LiveDataUnavailableError("Live RPC block metrics are stale or unavailable.")
        m = self.collector.latest_metrics()
        if m is None:
            raise LiveDataUnavailableError("No live blocks have been collected yet.")
        return m

    def calibration_status(self) -> dict[str, Any]:
        return {
            "adaptive_enabled": self.live_settings.enable_adaptive_calibration,
            "step_size": self.live_settings.aci_step_size,
            "live_states": self.aci_manager.monitoring_snapshot() if self.aci_manager is not None else [],
            "walkforward_benchmark": self.aci_walkforward,
            "limitations": (
                "Adaptive conformal updates use the confirmed-block inclusion-threshold proxy (p10/p25). "
                "ACI adapts to drift in that observed proxy and does not observe private order flow or the mempool."
            ),
        }

    def overview(self) -> dict:
        if not self.is_ready:
            raise ModelUnavailableError("Models/evaluation artifacts not available yet.")
        pct = str(self.registry["primary_threshold_percentile"])
        ev_pct = (self.evaluation or {}).get("by_percentile", {}).get(pct, {})
        return {
            "model_version": self.registry["model_version"],
            "extraction": self.registry.get("extraction"),
            "splits": self.registry.get("splits"),
            "primary_threshold_percentile": int(pct),
            "metrics": ev_pct.get("metrics", []),
            "replay": ev_pct.get("replay", {}),
            "recent_congestion": (self.evaluation or {}).get("recent_congestion", []),
            "limitations": LIMITATIONS_TEXT,
        }
