"""API route definitions."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.app.schemas.recommend import HealthResponse, RecommendRequest, RecommendResponse
from backend.app.services.estimator import ModelUnavailableError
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
        )
    except NotImplementedError as e:
        raise HTTPException(status_code=501, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ModelUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return RecommendResponse(**res)


@router.get("/overview")
def overview(request: Request) -> dict:
    svc = request.app.state.estimator
    try:
        return svc.overview()
    except ModelUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))
