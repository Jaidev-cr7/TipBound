"""Configuration loading: .env (secrets-free settings) + YAML pipeline config."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "ethereum"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST_DIR = DATA_DIR / "manifests"
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "ethereum"
SQL_DIR = REPO_ROOT / "sql" / "ethereum"
DOCS_DIR = REPO_ROOT / "docs"

PROCESSED_BLOCKS = PROCESSED_DIR / "ethereum_block_features.parquet"
EXTRACTION_MANIFEST = MANIFEST_DIR / "ethereum_extraction_manifest.json"
LIVE_DIR = DATA_DIR / "live"
LIVE_BLOCKS_DB = LIVE_DIR / "live_blocks.db"
ACI_STATE_DB = LIVE_DIR / "aci_state.db"


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env", override=False)
    except ImportError:  # pragma: no cover
        pass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class BQSettings:
    project_id: str | None
    location: str  # "AUTO" or explicit
    max_bytes_billed: int
    total_bytes_budget: int
    data_months: int


@dataclass
class LiveSettings:
    rpc_http_url: str | None
    rpc_fallback_http_url: str | None
    rpc_ws_url: str | None
    inference_mode: str  # "historical" | "live" | "explicit"
    enable_live_inference: bool
    enable_adaptive_calibration: bool
    aci_step_size: float
    block_buffer_size: int
    min_ready_blocks: int
    stale_after_seconds: int
    rpc_timeout_seconds: float
    receipt_batch_size: int
    max_concurrency: int
    poll_interval_seconds: float
    feature_version: str


def load_bq_settings() -> BQSettings:
    _load_dotenv()
    project = os.environ.get("GCP_PROJECT_ID") or None
    return BQSettings(
        project_id=project,
        location=os.environ.get("BQ_LOCATION", "AUTO") or "AUTO",
        max_bytes_billed=int(os.environ.get("BQ_MAX_BYTES_BILLED", 50 * 1024**3)),
        total_bytes_budget=int(os.environ.get("BQ_TOTAL_BYTES_BUDGET", 300 * 1024**3)),
        data_months=int(os.environ.get("DATA_MONTHS", 6)),
    )


def load_live_settings(chain: str = "ethereum") -> LiveSettings:
    _load_dotenv()
    cfg = load_pipeline_config(chain)
    lcfg = cfg.get("live", {})
    acfg = cfg.get("adaptive_calibration", {})
    mode = (os.environ.get("INFERENCE_MODE") or lcfg.get("inference_mode", "historical")).strip().lower()
    if mode not in ("historical", "live", "explicit"):
        raise ValueError(f"Invalid INFERENCE_MODE='{mode}'. Must be 'historical', 'live', or 'explicit'.")
    return LiveSettings(
        rpc_http_url=(os.environ.get("ETH_RPC_HTTP_URL") or "").strip() or None,
        rpc_fallback_http_url=(os.environ.get("ETH_RPC_FALLBACK_HTTP_URL") or "").strip() or None,
        rpc_ws_url=(os.environ.get("ETH_RPC_WS_URL") or "").strip() or None,
        inference_mode=mode,
        enable_live_inference=_env_bool("ENABLE_LIVE_INFERENCE", bool(lcfg.get("enable_live_inference", False))),
        enable_adaptive_calibration=_env_bool("ENABLE_ADAPTIVE_CALIBRATION", bool(acfg.get("enable", False))),
        aci_step_size=float(os.environ.get("ACI_STEP_SIZE") or acfg.get("step_size", 0.05)),
        block_buffer_size=int(os.environ.get("LIVE_BLOCK_BUFFER_SIZE") or lcfg.get("block_buffer_size", 256)),
        min_ready_blocks=int(lcfg.get("min_ready_blocks", 51)),
        stale_after_seconds=int(lcfg.get("stale_after_seconds", 90)),
        rpc_timeout_seconds=float(os.environ.get("LIVE_RPC_TIMEOUT") or lcfg.get("rpc_timeout_seconds", 15)),
        receipt_batch_size=int(lcfg.get("receipt_batch_size", 25)),
        max_concurrency=int(lcfg.get("max_concurrency", 4)),
        poll_interval_seconds=float(lcfg.get("poll_interval_seconds", 6)),
        feature_version=str(lcfg.get("feature_version", "v1_89f")),
    )


def load_pipeline_config(chain: str = "ethereum") -> dict[str, Any]:
    with open(CONFIG_DIR / f"{chain}.yaml") as f:
        return yaml.safe_load(f)
