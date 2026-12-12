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


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env", override=False)
    except ImportError:  # pragma: no cover
        pass


@dataclass
class BQSettings:
    project_id: str | None
    location: str  # "AUTO" or explicit
    max_bytes_billed: int
    total_bytes_budget: int
    data_months: int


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


def load_pipeline_config(chain: str = "ethereum") -> dict[str, Any]:
    with open(CONFIG_DIR / f"{chain}.yaml") as f:
        return yaml.safe_load(f)
