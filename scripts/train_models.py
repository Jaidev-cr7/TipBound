#!/usr/bin/env python
"""Train LightGBM quantile models (k x p) on the extracted data, conformal-calibrate, save artifacts."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time

import numpy as np
import pandas as pd

from chainfee.calibration.conformal import fit_conformal
from chainfee.config import ARTIFACT_DIR, EXTRACTION_MANIFEST, PROCESSED_BLOCKS, load_pipeline_config
from chainfee.data.extract import sha256_file
from chainfee.data.io import load_blocks
from chainfee.models.dataset import build_model_frame, pinball_loss
from chainfee.models.quantile import grid_search, save_model, train_one

log = logging.getLogger("train")


def qtag(p: float) -> str:
    return f"p{int(round(p * 100)):02d}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--percentiles", type=int, nargs="*", default=None)
    ap.add_argument("--no-grid", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_pipeline_config()
    mcfg = cfg["model"]
    seed = mcfg["seed"]
    np.random.seed(seed)

    t0 = time.time()
    raw = load_blocks()
    mf = build_model_frame(raw, cfg)
    feats = mf.features
    fcols = list(feats.columns)
    log.info("frame: %d blocks, %d features (%.1fs)", mf.n, len(fcols), time.time() - t0)
    data_sha = sha256_file(PROCESSED_BLOCKS)
    version = f"eth-{dt.datetime.now(dt.timezone.utc):%Y%m%d}-{data_sha[:8]}"
    idx = feats.index.to_numpy()
    observed = (mf.blocks["row_missing"].to_numpy() == 0)
    split_masks = {k: s.mask(mf.n) & observed for k, s in mf.splits.items()}
    split_info = {k: {"block_start": int(idx[s.start]), "block_end_inclusive": int(idx[s.end - 1]),
                      "rows": int(s.end - s.start),
                      "ts_start": str(mf.blocks["block_timestamp"].iloc[s.start]),
                      "ts_end": str(mf.blocks["block_timestamp"].iloc[s.end - 1])} for k, s in mf.splits.items()}

    X = feats.to_numpy(dtype=np.float32)
    percentiles = a.percentiles or [cfg["labels"]["threshold_percentile"], *cfg["labels"]["alt_threshold_percentiles"]]
    registry = {"model_version": version, "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "data_sha256": data_sha, "data_file": str(PROCESSED_BLOCKS.name),
                "features": fcols, "splits": split_info, "purge_blocks": cfg["splits"]["purge_blocks"],
                "seed": seed, "horizons": cfg["labels"]["horizons"], "quantiles": cfg["labels"]["quantiles"],
                "primary_threshold_percentile": cfg["labels"]["threshold_percentile"],
                "target_space": "log(target tip in wei)", "label_definition":
                    "target(t,k) = min over observed threshold(t+1..t+k); threshold = p-th pct of positive tips",
                "by_percentile": {}}
    if EXTRACTION_MANIFEST.exists():
        man = json.loads(EXTRACTION_MANIFEST.read_text())
        registry["extraction"] = {k: man.get(k) for k in ("extraction_start_ts", "extraction_end_ts", "records")}

    for pct in percentiles:
        out_dir = ARTIFACT_DIR / f"thr{pct}"
        out_dir.mkdir(parents=True, exist_ok=True)
        preds = pd.DataFrame({"block_number": idx})
        preds["split"] = ""
        for k, m in split_masks.items():
            preds.loc[m, "split"] = k
        entry = {"models": {}}
        best_params = {**mcfg["params"]}
        if not a.no_grid and mcfg.get("grid"):
            k_g, p_g = 3, 0.9
            y = np.log(mf.targets[(pct, k_g)].to_numpy())
            tr = split_masks["train"] & np.isfinite(y)
            va = split_masks["validation"] & np.isfinite(y)
            best_params, grid_res = grid_search(X[tr], y[tr], X[va], y[va], p_g, mcfg["params"], mcfg["grid"],
                                                mcfg["num_boost_round"], mcfg["early_stopping_rounds"], seed)
            entry["grid_search"] = {"k": k_g, "p": p_g, "results": grid_res, "selected": best_params}
        for k in cfg["labels"]["horizons"]:
            target = mf.targets[(pct, k)].to_numpy()
            y = np.log(target)
            preds[f"target_k{k}"] = target
            tr = split_masks["train"] & np.isfinite(y)
            va = split_masks["validation"] & np.isfinite(y)
            ca = split_masks["calibration"] & np.isfinite(y)
            for p in cfg["labels"]["quantiles"]:
                t1 = time.time()
                model = train_one(X[tr], y[tr], X[va], y[va], p, best_params, mcfg["num_boost_round"],
                                  mcfg["early_stopping_rounds"], seed)
                pred_all = model.predict(X, num_iteration=model.best_iteration)
                corr = fit_conformal(y[ca], pred_all[ca], p)
                name = f"lgbm_k{k}_{qtag(p)}"
                save_model(model, out_dir / f"{name}.txt")
                np.save(out_dir / f"{name}_cal_scores.npy", (y[ca] - pred_all[ca]).astype(np.float32))
                preds[f"pred_k{k}_{qtag(p)}"] = pred_all.astype(np.float32)
                imp = model.feature_importance("gain")
                top = sorted(zip(fcols, imp.tolist()), key=lambda t: -t[1])[:15]
                entry["models"][name] = {
                    "file": f"thr{pct}/{name}.txt", "horizon": k, "quantile": p,
                    "best_iteration": model.best_iteration, "params": best_params,
                    "n_train": int(tr.sum()), "n_validation": int(va.sum()), "n_calibration": int(ca.sum()),
                    "val_pinball_log": pinball_loss(y[va], pred_all[va], p),
                    "calibration": corr.to_dict(),
                    "raw_calibration_coverage": float(np.mean(y[ca] <= pred_all[ca])),
                    "top_features_gain": top,
                    "train_seconds": round(time.time() - t1, 1),
                }
                log.info("thr%d %s: iters=%d corr=%.4f raw cal cov=%.3f (%.1fs)", pct, name, model.best_iteration,
                         corr.correction, entry["models"][name]["raw_calibration_coverage"], time.time() - t1)
        preds.to_parquet(out_dir / "predictions.parquet", compression="zstd", index=False)
        registry["by_percentile"][str(pct)] = entry
        (ARTIFACT_DIR / "registry.json").write_text(json.dumps(registry, indent=2, default=str))
    log.info("done in %.1fs; version %s", time.time() - t0, version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
