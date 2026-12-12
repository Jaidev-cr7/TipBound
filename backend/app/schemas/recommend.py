"""Pydantic schemas for the TipBound FastAPI service."""
from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class RecentNetworkFeatures(BaseModel):
    """Recent Ethereum network state at prediction time t.

    Provide either explicit EIP-1559 header fields (`base_fee_per_gas_wei`, `gas_used`, `gas_limit`)
    plus any feature overrides, or leave empty to score against the latest extracted block.
    """
    base_fee_per_gas_wei: int | None = Field(default=None, gt=0)
    gas_used: int | None = Field(default=None, ge=0)
    gas_limit: int | None = Field(default=None, gt=1)
    feature_overrides: dict[str, float] = Field(default_factory=dict)

    @field_validator("feature_overrides")
    @classmethod
    def _validate_finite_overrides(cls, v: dict[str, float]) -> dict[str, float]:
        for k, val in v.items():
            if not math.isfinite(val):
                raise ValueError(f"feature_overrides['{k}'] must be a finite number")
        return v

    @model_validator(mode="after")
    def _validate_gas_bounds(self) -> "RecentNetworkFeatures":
        if self.gas_used is not None and self.gas_limit is not None and self.gas_used > self.gas_limit:
            raise ValueError("gas_used cannot exceed gas_limit")
        return self


class RecommendRequest(BaseModel):
    chain: str = Field(default="ethereum", description="Active chain: ethereum (bitcoin, tron planned)")
    asset: Literal["ETH", "USDT", "USDC"] = Field(default="ETH")
    confirmation_horizon: Literal[1, 3, 10] = Field(default=3)
    desired_probability: Literal[0.5, 0.9, 0.95] = Field(default=0.95)
    recent_network_features: RecentNetworkFeatures | None = None
    gas_used_override: int | None = Field(default=None, ge=21000)
    inference_mode: Literal["live", "historical", "explicit"] | None = Field(
        default=None,
        description="Optional override for configured INFERENCE_MODE (live | historical | explicit).",
    )
    use_adaptive_calibration: bool | None = Field(
        default=None,
        description="Optional override for ENABLE_ADAPTIVE_CALIBRATION.",
    )


class CalibrationInfo(BaseModel):
    method: str
    nominal_probability: float
    calibration_samples: int
    conformal_correction_log_wei: float
    static_conformal_correction_log_wei: float | None = None
    adaptive_correction_log_wei: float | None = None
    adaptive_matured_observations: int | None = None
    empirical_test_coverage: float | None = None


class RecommendResponse(BaseModel):
    chain: str
    asset: str
    asset_contract_address: str | None
    confirmation_horizon: int
    target_probability: float
    recommended_priority_fee_gwei: float
    recommended_priority_fee_wei: int
    raw_model_priority_fee_gwei: float
    current_base_fee_gwei: float
    computed_next_base_fee_gwei: float
    suggested_max_fee_per_gas_gwei: float
    estimated_gas_used: int
    gas_estimate_source: str
    estimated_total_cost_eth: float
    calibration: CalibrationInfo
    model_version: str
    reference_block_number: int | None
    inference_source: str = "historical_snapshot"
    data_freshness_seconds: float | None = None
    limitations: str


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    model_version: str | None
    active_chains: list[str]
    planned_chains: list[str]
    inference_mode: str = "historical"
    live_enabled: bool = False
    adaptive_calibration_enabled: bool = False
