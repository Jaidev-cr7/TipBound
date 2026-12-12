"""API tests: missing-model safety (never fabricates), validation, and real inference with temp artifacts."""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import create_app
from chainfee.calibration.conformal import fit_conformal
from chainfee.features.build import build_features, prepare_blocks
from chainfee.features.eip1559 import next_base_fee
from tests.conftest import make_blocks


def test_missing_models_returns_503_never_fabricates(tmp_path):
    app = create_app(artifact_dir=tmp_path / "empty_artifacts", data_path=tmp_path / "missing.parquet")
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["models_loaded"] is False

    r = client.post("/recommend", json={"chain": "ethereum", "asset": "ETH", "confirmation_horizon": 3, "desired_probability": 0.95})
    assert r.status_code == 503


def test_planned_chain_returns_501(tmp_path):
    app = create_app(artifact_dir=tmp_path, data_path=tmp_path / "missing.parquet")
    client = TestClient(app)
    r = client.post("/recommend", json={"chain": "bitcoin", "asset": "ETH", "confirmation_horizon": 3, "desired_probability": 0.95})
    assert r.status_code == 501


def test_invalid_gas_bounds_rejected(tmp_path):
    app = create_app(artifact_dir=tmp_path, data_path=tmp_path / "missing.parquet")
    client = TestClient(app)
    r = client.post("/recommend", json={
        "chain": "ethereum", "asset": "ETH", "confirmation_horizon": 3, "desired_probability": 0.95,
        "recent_network_features": {"base_fee_per_gas_wei": 10_000_000_000, "gas_used": 40_000_000, "gas_limit": 30_000_000},
    })
    assert r.status_code == 422


def test_recommend_with_trained_model(tmp_path):
    raw = make_blocks(n=200, seed=7)
    data_path = tmp_path / "blocks.parquet"
    raw.to_parquet(data_path, index=False)

    feats = build_features(prepare_blocks(raw))
    fcols = list(feats.columns)
    X = feats.to_numpy(dtype=np.float32)
    y = np.log(np.full(len(X), 2e9))

    m = lgb.train({"objective": "quantile", "alpha": 0.95, "verbose": -1, "num_leaves": 7},
                  lgb.Dataset(X[:150], y[:150]), num_boost_round=10)
    art = tmp_path / "artifacts"
    (art / "thr10").mkdir(parents=True)
    m.save_model(str(art / "thr10" / "lgbm_k3_p95.txt"))
    cal = fit_conformal(y[150:], m.predict(X[150:]), 0.95)
    reg = {
        "model_version": "test-v1",
        "features": fcols,
        "primary_threshold_percentile": 10,
        "by_percentile": {"10": {"models": {"lgbm_k3_p95": {
            "file": "thr10/lgbm_k3_p95.txt", "horizon": 3, "quantile": 0.95, "calibration": cal.to_dict(),
        }}}},
    }
    (art / "registry.json").write_text(json.dumps(reg))

    client = TestClient(create_app(artifact_dir=art, data_path=data_path))
    assert client.get("/health").json()["models_loaded"] is True

    resp = client.post("/recommend", json={
        "chain": "ethereum", "asset": "USDT", "confirmation_horizon": 3, "desired_probability": 0.95,
        "recent_network_features": {"base_fee_per_gas_wei": 10_000_000_000, "gas_used": 30_000_000, "gas_limit": 30_000_000},
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["asset"] == "USDT"
    assert body["asset_contract_address"] == "0xdac17f958d2ee523a2206206994597c13d831ec7"
    assert body["computed_next_base_fee_gwei"] == next_base_fee(10_000_000_000, 30_000_000, 30_000_000) / 1e9
    assert body["suggested_max_fee_per_gas_gwei"] > body["computed_next_base_fee_gwei"]
    assert body["model_version"] == "test-v1"
    assert "proxy" in body["limitations"].lower()
