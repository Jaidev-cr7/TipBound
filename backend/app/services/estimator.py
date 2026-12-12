"""Inference service: loads real LightGBM artifacts + conformal calibration. Never fabricates."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from chainfee.chains import ETHEREUM_ASSETS, PLANNED_CHAINS
from chainfee.config import ARTIFACT_DIR, PROCESSED_BLOCKS, load_pipeline_config
from chainfee.data.io import load_blocks
from chainfee.data.token_transfers import estimate_transaction_cost_wei
from chainfee.features.build import build_features, prepare_blocks
from chainfee.features.eip1559 import max_base_fee_after, next_base_fee
from chainfee.models.quantile import load_model

GWEI = 1e9
LIMITATIONS_TEXT = (
    "Read-only analytics. Predictions target a historical inclusion-threshold proxy (p10 of positive "
    "confirmed tips) rather than observed mempool inclusion. Private order flow, MEV bundles, and "
    "builder policies are not observable in confirmed-block tables; confirmation is never guaranteed."
)


class ModelUnavailableError(RuntimeError):
    pass


def _qtag(p: float) -> str:
    return f"p{int(round(p * 100)):02d}"


class EthereumEstimatorService:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR, data_path: Path = PROCESSED_BLOCKS):
        self.artifact_dir = artifact_dir
        self.data_path = data_path
        self.registry: dict | None = None
        self.evaluation: dict | None = None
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
        self._load_latest_context()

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

    def recommend(self, *, chain: str, asset: str, horizon: int, probability: float,
                  recent: dict | None = None, gas_used_override: int | None = None) -> dict:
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

        recent = recent or {}
        base_fee_wei = recent.get("base_fee_per_gas_wei")
        gas_used = recent.get("gas_used")
        gas_limit = recent.get("gas_limit")
        ref_block = None
        if base_fee_wei is None or gas_used is None or gas_limit is None:
            if not self._latest_row:
                raise ModelUnavailableError(
                    "recent_network_features (base_fee_per_gas_wei, gas_used, gas_limit) are required when "
                    "no local extracted block dataset is loaded."
                )
            base_fee_wei = base_fee_wei if base_fee_wei is not None else self._latest_row["base_fee_per_gas_wei"]
            gas_used = gas_used if gas_used is not None else self._latest_row["gas_used"]
            gas_limit = gas_limit if gas_limit is not None else self._latest_row["gas_limit"]
            ref_block = self._latest_row["block_number"]

        next_bf_wei = next_base_fee(base_fee_wei, gas_used, gas_limit)

        fcols = self.registry["features"]
        fmap = dict(self._latest_features) if self._latest_features else {c: np.nan for c in fcols}
        fmap["log_base_fee"] = float(np.log(base_fee_wei / GWEI))
        fmap["log_next_base_fee"] = float(np.log(next_bf_wei / GWEI))
        fmap["next_base_fee_change"] = float(next_bf_wei / base_fee_wei - 1.0)
        fmap["fullness"] = float(gas_used / gas_limit)
        fmap["gas_limit_m"] = float(gas_limit / 1e6)
        for k_ov, v_ov in (recent.get("feature_overrides") or {}).items():
            if k_ov in fmap:
                fmap[k_ov] = float(v_ov)

        x = np.array([[fmap.get(c, np.nan) for c in fcols]], dtype=np.float32)
        model = self.models[key]
        raw_log = float(model.predict(x)[0])

        pct = str(self.registry["primary_threshold_percentile"])
        m_meta = self.registry["by_percentile"][pct]["models"][f"lgbm_k{horizon}_{_qtag(probability)}"]
        cal = m_meta["calibration"]
        corr = float(cal["correction"])
        cal_log = raw_log + corr

        raw_tip_wei = max(1, int(round(float(np.exp(raw_log)))))
        cal_tip_wei = max(1, int(round(float(np.exp(cal_log)))))

        # Suggested maxFeePerGas: upper bound on base fee over the horizon + calibrated priority fee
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
                "method": "one_sided_split_conformal",
                "nominal_probability": float(cal["nominal"]),
                "calibration_samples": int(cal["n"]),
                "conformal_correction_log_wei": round(corr, 6),
                "empirical_test_coverage": self._empirical_test_coverage(horizon, probability),
            },
            "model_version": self.registry["model_version"],
            "reference_block_number": ref_block,
            "limitations": LIMITATIONS_TEXT,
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
