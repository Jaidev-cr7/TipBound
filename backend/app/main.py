"""FastAPI application factory for TipBound."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router
from backend.app.services.estimator import EthereumEstimatorService
from chainfee.config import ARTIFACT_DIR, PROCESSED_BLOCKS


def create_app(artifact_dir: Path = ARTIFACT_DIR, data_path: Path = PROCESSED_BLOCKS) -> FastAPI:
    app = FastAPI(
        title="TipBound — Calibrated Blockchain Transaction Fee Intelligence",
        version="0.1.0",
        description="Read-only Ethereum priority-fee quantile estimation with split-conformal calibration.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.state.estimator = EthereumEstimatorService(artifact_dir=artifact_dir, data_path=data_path)
    app.include_router(router)
    return app


app = create_app()
