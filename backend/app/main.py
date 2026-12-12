"""FastAPI application factory for TipBound with optional live RPC collector and ACI lifespan."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router
from backend.app.services.estimator import EthereumEstimatorService
from chainfee.calibration.adaptive import AdaptiveConformalManager
from chainfee.config import (
    ACI_STATE_DB,
    ARTIFACT_DIR,
    LIVE_BLOCKS_DB,
    PROCESSED_BLOCKS,
    LiveSettings,
    load_live_settings,
    load_pipeline_config,
)
from chainfee.live.collector import LiveBlockCollector
from chainfee.live.rpc import EthereumRPCClient
from chainfee.live.store import LiveBlockStore


def create_app(
    artifact_dir: Path = ARTIFACT_DIR,
    data_path: Path = PROCESSED_BLOCKS,
    live_settings: LiveSettings | None = None,
    collector: LiveBlockCollector | None = None,
    aci_manager: AdaptiveConformalManager | None = None,
    aci_db_path: Path = ACI_STATE_DB,
    live_db_path: Path = LIVE_BLOCKS_DB,
) -> FastAPI:
    settings = live_settings or load_live_settings()
    cfg = load_pipeline_config()
    acfg = cfg.get("adaptive_calibration", {})

    if aci_manager is None:
        aci_manager = AdaptiveConformalManager(
            db_path=aci_db_path,
            step_size=settings.aci_step_size,
            rolling_window=int(acfg.get("rolling_window", 200)),
            deterioration_threshold=float(acfg.get("deterioration_threshold", 0.08)),
            min_correction=acfg.get("min_correction", -6.0),
            max_correction=acfg.get("max_correction", 6.0),
        )

    owns_rpc = False
    rpc_client: EthereumRPCClient | None = None
    if collector is None and settings.enable_live_inference and settings.rpc_http_url:
        owns_rpc = True
        rpc_client = EthereumRPCClient(
            http_url=settings.rpc_http_url,
            ws_url=settings.rpc_ws_url,
            fallback_http_url=settings.rpc_fallback_http_url,
            timeout=settings.rpc_timeout_seconds,
            max_concurrency=settings.max_concurrency,
            receipt_batch_size=settings.receipt_batch_size,
        )
        store = LiveBlockStore(db_path=live_db_path)
        collector = LiveBlockCollector(
            rpc=rpc_client,
            store=store,
            buffer_size=settings.block_buffer_size,
            min_ready_blocks=settings.min_ready_blocks,
            stale_after_seconds=settings.stale_after_seconds,
            poll_interval_seconds=settings.poll_interval_seconds,
            feature_version=settings.feature_version,
            windows=tuple(cfg["features"]["windows"]),
        )

    service = EthereumEstimatorService(
        artifact_dir=artifact_dir,
        data_path=data_path,
        live_settings=settings,
        collector=collector,
        aci_manager=aci_manager,
    )
    if collector is not None:
        if service.registry:
            collector.expected_features = service.registry["features"]
        collector.on_block_collected = service.on_live_block_collected

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if collector is not None and settings.enable_live_inference and owns_rpc:
            collector.start()
        try:
            yield
        finally:
            if collector is not None and owns_rpc:
                await collector.stop()
            if rpc_client is not None:
                await rpc_client.aclose()

    app = FastAPI(
        title="TipBound — Calibrated Blockchain Transaction Fee Intelligence",
        version="0.2.0",
        description="Read-only Ethereum priority-fee quantile estimation with static & adaptive conformal calibration.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.state.estimator = service
    app.include_router(router)
    return app


app = create_app()
