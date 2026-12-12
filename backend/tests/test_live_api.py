"""API tests for live endpoints, stale-data protection, explicit mode, and adaptive calibration."""
from __future__ import annotations

import datetime as dt
import json

import lightgbm as lgb
import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import create_app
from chainfee.calibration.adaptive import AdaptiveConformalManager
from chainfee.calibration.conformal import fit_conformal
from chainfee.config import LiveSettings
from chainfee.features.build import build_features, prepare_blocks
from chainfee.live.collector import LiveBlockCollector
from chainfee.live.rpc import EthereumRPCClient
from chainfee.live.store import LiveBlockStore
from tests.conftest import make_blocks


def _build_temp_artifacts(tmp_path):
    raw = make_blocks(n=200, seed=11)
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
        "model_version": "test-live-v1",
        "features": fcols,
        "primary_threshold_percentile": 10,
        "by_percentile": {"10": {"models": {"lgbm_k3_p95": {
            "file": "thr10/lgbm_k3_p95.txt", "horizon": 3, "quantile": 0.95, "calibration": cal.to_dict(),
        }}}},
    }
    (art / "registry.json").write_text(json.dumps(reg))
    return art, data_path, raw


def _live_settings(mode="live", enable_live=True, enable_aci=True):
    return LiveSettings(
        rpc_http_url="http://mock.local",
        rpc_fallback_http_url=None,
        rpc_ws_url=None,
        inference_mode=mode,
        enable_live_inference=enable_live,
        enable_adaptive_calibration=enable_aci,
        aci_step_size=0.05,
        block_buffer_size=120,
        min_ready_blocks=51,
        stale_after_seconds=120,
        rpc_timeout_seconds=5.0,
        receipt_batch_size=10,
        max_concurrency=2,
        poll_interval_seconds=6.0,
        feature_version="v1_89f",
    )


def test_live_mode_returns_503_when_unavailable_or_stale(tmp_path):
    art, data_path, raw = _build_temp_artifacts(tmp_path)
    # 1. No collector -> 503 for live mode and /live/metrics
    client = TestClient(create_app(
        artifact_dir=art, data_path=data_path,
        live_settings=_live_settings(mode="live", enable_live=False, enable_aci=False),
        aci_db_path=tmp_path / "aci.db",
    ))
    assert client.get("/live/status").status_code == 200
    assert client.get("/live/metrics").status_code == 503
    r = client.post("/recommend", json={"chain": "ethereum", "asset": "ETH", "confirmation_horizon": 3, "desired_probability": 0.95})
    assert r.status_code == 503

    # 2. Historical fallback explicitly requested still works!
    rh = client.post("/recommend", json={
        "chain": "ethereum", "asset": "ETH", "confirmation_horizon": 3, "desired_probability": 0.95,
        "inference_mode": "historical",
    })
    assert rh.status_code == 200
    assert rh.json()["inference_source"] == "historical_snapshot"

    # 3. Stale live blocks (timestamps in past) -> 503 (never silently serves stale data as live!)
    store = LiveBlockStore(tmp_path / "stale.db")
    for _, row in raw.tail(60).iterrows():
        rec = row.to_dict()
        rec["block_timestamp"] = row["block_timestamp"].isoformat()
        store.insert_block(rec)
    collector = LiveBlockCollector(EthereumRPCClient(None), store, min_ready_blocks=51, stale_after_seconds=60)
    client_stale = TestClient(create_app(
        artifact_dir=art, data_path=data_path,
        live_settings=_live_settings(mode="live", enable_live=False, enable_aci=False),
        collector=collector, aci_db_path=tmp_path / "aci2.db",
    ))
    assert client_stale.get("/live/status").json()["stale"] is True
    assert client_stale.post("/recommend", json={"chain": "ethereum", "asset": "ETH", "confirmation_horizon": 3, "desired_probability": 0.95}).status_code == 503


def test_live_mode_fresh_blocks_and_aci_recommendation(tmp_path):
    art, data_path, raw = _build_temp_artifacts(tmp_path)
    store = LiveBlockStore(tmp_path / "fresh.db")
    now = dt.datetime.now(dt.timezone.utc)
    tail = raw.tail(60).reset_index(drop=True)
    for idx, row in tail.iterrows():
        rec = row.to_dict()
        rec["block_timestamp"] = (now - dt.timedelta(seconds=(len(tail) - 1 - idx) * 12)).isoformat()
        store.insert_block(rec)

    collector = LiveBlockCollector(EthereumRPCClient(None), store, min_ready_blocks=51, stale_after_seconds=120)
    collector.rpc_connected = True
    aci = AdaptiveConformalManager(db_path=tmp_path / "aci.db", step_size=0.05)

    client = TestClient(create_app(
        artifact_dir=art, data_path=data_path,
        live_settings=_live_settings(mode="live", enable_live=False, enable_aci=True),
        collector=collector, aci_manager=aci,
    ))
    st = client.get("/live/status").json()
    assert st["buffer_ready"] is True and st["stale"] is False

    lm = client.get("/live/metrics")
    assert lm.status_code == 200
    assert lm.json()["block_number"] == int(tail["block_number"].iloc[-1])

    rec = client.post("/recommend", json={"chain": "ethereum", "asset": "USDC", "confirmation_horizon": 3, "desired_probability": 0.95})
    assert rec.status_code == 200
    body = rec.json()
    assert body["inference_source"] == "live_rpc"
    assert body["calibration"]["method"] == "one_sided_adaptive_conformal"
    assert body["data_freshness_seconds"] is not None

    cs = client.get("/calibration/status")
    assert cs.status_code == 200
    assert cs.json()["adaptive_enabled"] is True
    assert len(cs.json()["live_states"]) == 1
    assert cs.json()["live_states"][0]["pending_observations"] == 1


def test_explicit_mode_rejects_missing_features(tmp_path):
    art, data_path, _ = _build_temp_artifacts(tmp_path)
    client = TestClient(create_app(
        artifact_dir=art, data_path=data_path,
        live_settings=_live_settings(mode="explicit", enable_live=False, enable_aci=False),
        aci_db_path=tmp_path / "aci3.db",
    ))
    r = client.post("/recommend", json={"chain": "ethereum", "asset": "ETH", "confirmation_horizon": 3, "desired_probability": 0.95})
    assert r.status_code == 400
