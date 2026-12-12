"""Assemble the modelling frame: causal features + forward-min proxy targets + baselines + splits."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from chainfee.features.build import build_features, prepare_blocks
from chainfee.labels.targets import forward_min_target, threshold_series
from chainfee.models.splits import Split, chronological_splits


@dataclass
class ModelFrame:
    blocks: pd.DataFrame          # contiguous, indexed by block_number
    features: pd.DataFrame        # float32, same index
    thresholds: dict[int, pd.Series]               # percentile -> threshold(t) in wei
    targets: dict[tuple[int, int], pd.Series]      # (percentile, k) -> target(t,k) in wei
    splits: dict[str, Split]

    @property
    def n(self) -> int:
        return len(self.features)


def build_model_frame(raw: pd.DataFrame, cfg: dict) -> ModelFrame:
    blocks = prepare_blocks(raw)
    feats = build_features(blocks, windows=tuple(cfg["features"]["windows"]))
    pcts = [cfg["labels"]["threshold_percentile"], *cfg["labels"].get("alt_threshold_percentiles", [])]
    thresholds = {p: threshold_series(blocks, p) for p in pcts}
    targets = {(p, k): forward_min_target(thresholds[p], k, cfg["labels"]["min_observed_in_window"])
               for p in pcts for k in cfg["labels"]["horizons"]}
    s = cfg["splits"]
    splits = chronological_splits(len(feats), {k: s[k] for k in ("train", "validation", "calibration", "test")},
                                  purge=s["purge_blocks"])
    return ModelFrame(blocks, feats, thresholds, targets, splits)


def pinball_loss(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    y, q = np.asarray(y, float), np.asarray(q, float)
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))
