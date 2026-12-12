"""LightGBM quantile regression on log(target tip in Wei), CPU only.

Quantiles are equivariant under monotone transforms, so the alpha-quantile of log(Y) maps back to
the alpha-quantile of Y via exp(); training in log space handles the heavy right tail of tips.
"""
from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from chainfee.models.dataset import pinball_loss

log = logging.getLogger("chainfee.models")


def train_one(X_tr, y_tr, X_va, y_va, alpha: float, params: dict, num_boost_round: int,
              early_stopping_rounds: int, seed: int) -> lgb.Booster:
    p = {**params, "objective": "quantile", "alpha": alpha, "metric": "quantile",
         "seed": seed, "deterministic": True, "force_row_wise": True, "device_type": "cpu"}
    dtr = lgb.Dataset(X_tr, y_tr, free_raw_data=True)
    dva = lgb.Dataset(X_va, y_va, reference=dtr, free_raw_data=True)
    return lgb.train(p, dtr, num_boost_round=num_boost_round, valid_sets=[dva], valid_names=["validation"],
                     callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False), lgb.log_evaluation(0)])


def grid_search(X_tr, y_tr, X_va, y_va, alpha, base_params, grid: dict, rounds, es, seed) -> tuple[dict, list]:
    keys = sorted(grid)
    results = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = {**base_params, **dict(zip(keys, combo))}
        m = train_one(X_tr, y_tr, X_va, y_va, alpha, params, rounds, es, seed)
        loss = pinball_loss(y_va, m.predict(X_va, num_iteration=m.best_iteration), alpha)
        results.append({"params": dict(zip(keys, combo)), "val_pinball": loss, "best_iteration": m.best_iteration})
        log.info("grid %s -> val pinball %.5f (iter %d)", dict(zip(keys, combo)), loss, m.best_iteration)
    best = min(results, key=lambda r: r["val_pinball"])
    return {**base_params, **best["params"]}, results


def save_model(m: lgb.Booster, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save_model(str(path), num_iteration=m.best_iteration)


def load_model(path: Path) -> lgb.Booster:
    return lgb.Booster(model_file=str(path))
