"""API route definitions."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.app.schemas.recommend import HealthResponse, RecommendRequest, RecommendResponse
from backend.app.services.estimator import LiveDataUnavailableError, ModelUnavailableError
from chainfee.chains import PLANNED_CHAINS

router = APIRouter()


@router.get("/")
def root() -> dict:
    return {
        "service": "TipBound — Calibrated Blockchain Transaction Fee Intelligence",
        "endpoints": {
            "health": "/health",
            "recommend": "POST /recommend",
            "overview": "/overview",
            "live_status": "/live/status",
            "live_metrics": "/live/metrics",
            "calibration_status": "/calibration/status",
            "api_docs": "/docs",
        },
        "frontend_dev_url": "http://localhost:5173",
    }


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    svc = request.app.state.estimator
    return HealthResponse(
        status="ok" if svc.is_ready else "degraded_no_models",
        models_loaded=svc.is_ready,
        model_version=svc.registry["model_version"] if svc.registry else None,
        active_chains=["ethereum"],
        planned_chains=sorted(PLANNED_CHAINS),
        inference_mode=svc.live_settings.inference_mode,
        live_enabled=svc.live_settings.enable_live_inference,
        adaptive_calibration_enabled=svc.live_settings.enable_adaptive_calibration,
    )


@router.post("/recommend", response_model=RecommendResponse)
def recommend(body: RecommendRequest, request: Request) -> RecommendResponse:
    svc = request.app.state.estimator
    try:
        res = svc.recommend(
            chain=body.chain,
            asset=body.asset,
            horizon=body.confirmation_horizon,
            probability=body.desired_probability,
            recent=body.recent_network_features.model_dump() if body.recent_network_features else None,
            gas_used_override=body.gas_used_override,
            inference_mode=body.inference_mode,
            use_adaptive_calibration=body.use_adaptive_calibration,
        )
    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except (ModelUnavailableError, LiveDataUnavailableError) as e:
        raise HTTPException(status_code=503, detail=str(e))
    return RecommendResponse(**res)


@router.get("/live/status")
def live_status(request: Request) -> dict:
    return request.app.state.estimator.live_status()


@router.get("/live/metrics")
def live_metrics(request: Request) -> dict:
    try:
        return request.app.state.estimator.live_metrics()
    except LiveDataUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/calibration/status")
def calibration_status(request: Request) -> dict:
    return request.app.state.estimator.calibration_status()


@router.get("/overview")
def overview(request: Request) -> dict:
    svc = request.app.state.estimator
    try:
        return svc.overview()
    except ModelUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))
