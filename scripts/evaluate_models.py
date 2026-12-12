#!/usr/bin/env python
"""Evaluate trained LightGBM quantile models + conformal calibration + baselines on the held-out TEST split.

Generates:
  - artifacts/ethereum/evaluation_summary.json
  - artifacts/ethereum/plots/*.png
  - EVALUATION.md (populated exclusively from actual test-set computations)
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chainfee.config import ARTIFACT_DIR, REPO_ROOT, load_pipeline_config
from chainfee.data.io import load_blocks
from chainfee.evaluation.metrics import evaluate_policy
from chainfee.evaluation.replay import run_replay, strict_truncation_check
from chainfee.features.build import build_features, prepare_blocks
from chainfee.features.eip1559 import next_base_fee_array
from chainfee.models.baselines import baseline_empirical, baseline_wallet
from chainfee.models.dataset import build_model_frame
from chainfee.models.quantile import load_model

log = logging.getLogger("evaluate")
GWEI = 1e9


def qtag(p: float) -> str:
    return f"p{int(round(p * 100)):02d}"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    reg_path = ARTIFACT_DIR / "registry.json"
    if not reg_path.exists():
        print(f"FAIL: {reg_path} missing. Run `make train` first.", file=sys.stderr)
        return 1

    cfg = load_pipeline_config()
    registry = json.loads(reg_path.read_text())
    raw = load_blocks()
    mf = build_model_frame(raw, cfg)

    test_split = mf.splits["test"]
    observed = mf.blocks["row_missing"].to_numpy() == 0
    test_mask = test_split.mask(mf.n) & observed
    test_idx = np.flatnonzero(test_mask)

    # High-congestion periods: top 5% of test blocks by base_fee_per_gas_wei (or fullness tie-break).
    bf_all = pd.to_numeric(mf.blocks["base_fee_per_gas_wei"], errors="coerce").to_numpy(dtype=float)
    full_all = pd.to_numeric(mf.blocks["block_fullness"], errors="coerce").to_numpy(dtype=float)
    hc_q = cfg["evaluation"]["high_congestion_quantile"]
    bf_thresh = float(np.nanquantile(bf_all[test_mask], hc_q))
    congested_test = bf_all[test_mask] >= bf_thresh

    nb_all = next_base_fee_array(
        mf.blocks["base_fee_per_gas_wei"].to_numpy(dtype=object),
        mf.blocks["gas_used"].to_numpy(dtype=object),
        mf.blocks["gas_limit"].to_numpy(dtype=object),
    )
    next_base_test = np.array([float(x) if x is not None else np.nan for x in nb_all[test_mask]])
    block_nums_test = mf.blocks.index.to_numpy()[test_mask]

    plots_dir = ARTIFACT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_version": registry["model_version"],
        "test_split": registry["splits"]["test"],
        "high_congestion_quantile": hc_q,
        "high_congestion_base_fee_gwei_threshold": bf_thresh / GWEI,
        "by_percentile": {},
        "plots": [],
    }

    wallet_map = {float(k): int(v) for k, v in cfg["baselines"]["wallet_percentile_map"].items()}
    wallet_window = cfg["baselines"]["wallet_window"]
    emp_window = cfg["baselines"]["empirical_window"]
    ref_gas = cfg["evaluation"]["reference_gas_used"]

    primary_pct = cfg["labels"]["threshold_percentile"]
    primary_rows_for_plots = {}

    for pct_str, pct_entry in registry["by_percentile"].items():
        pct = int(pct_str)
        preds_df = pd.read_parquet(ARTIFACT_DIR / f"thr{pct}" / "predictions.parquet")
        pct_metrics = []
        replay_tables = {}

        for k in cfg["labels"]["horizons"]:
            target_series = mf.targets[(pct, k)]
            target_test = target_series.to_numpy()[test_mask]

            for p in cfg["labels"]["quantiles"]:
                name = f"lgbm_k{k}_{qtag(p)}"
                m_info = pct_entry["models"][name]
                corr = float(m_info["calibration"]["correction"])
                raw_log = preds_df[f"pred_k{k}_{qtag(p)}"].to_numpy(dtype=float)[test_mask]
                cal_log = raw_log + corr

                lgbm_raw_wei = np.exp(raw_log)
                lgbm_cal_wei = np.exp(cal_log)

                wpct = wallet_map.get(p, 50)
                base_a_wei = baseline_wallet(mf.blocks, wpct, wallet_window).to_numpy()[test_mask]
                base_b_wei = baseline_empirical(target_series, k, p, emp_window).to_numpy()[test_mask]

                policies = {
                    "lgbm_calibrated": lgbm_cal_wei,
                    "lgbm_raw": lgbm_raw_wei,
                    f"baseline_a_wallet_p{wpct}": base_a_wei,
                    "baseline_b_empirical": base_b_wei,
                }
                for pol_name, rec_wei in policies.items():
                    ev = evaluate_policy(rec_wei, target_test, p, congested=congested_test)
                    ev.update({"threshold_percentile": pct, "horizon": k, "probability": p, "policy": pol_name})
                    pct_metrics.append(ev)

                rep = run_replay(
                    block_numbers=block_nums_test,
                    target_wei=target_test,
                    next_base_fee_wei=next_base_test,
                    recommendations=policies,
                    congested=congested_test,
                    reference_gas=ref_gas,
                    nominal=p,
                )
                replay_tables[f"k{k}_{qtag(p)}"] = rep.per_policy.to_dict(orient="records")
                if pct == primary_pct and k == 3 and p == 0.95:
                    primary_rows_for_plots["k3_p95"] = {
                        "ts": mf.blocks["block_timestamp"].iloc[test_idx].to_numpy(),
                        "target_gwei": target_test / GWEI,
                        "lgbm_cal_gwei": lgbm_cal_wei / GWEI,
                        "lgbm_raw_gwei": lgbm_raw_wei / GWEI,
                        "base_a_gwei": base_a_wei / GWEI,
                        "base_b_gwei": base_b_wei / GWEI,
                        "fullness": full_all[test_mask],
                        "base_fee_gwei": bf_all[test_mask] / GWEI,
                    }

        # Strict truncation check on a sample of test points for the primary model k=3, p=0.95
        trunc_check = []
        if pct == primary_pct:
            m_k3 = load_model(ARTIFACT_DIR / f"thr{pct}" / "lgbm_k3_p95.txt")
            corr_k3 = float(pct_entry["models"]["lgbm_k3_p95"]["calibration"]["correction"])
            vec_all = np.exp(preds_df["pred_k3_p95"].to_numpy(dtype=float) + corr_k3)
            # Map contiguous positions back to raw dataframe positions for truncation test
            sample_positions = [int(p) for p in np.linspace(test_split.start + 60, len(raw) - 20, 5)]
            raw_bn_to_vec = dict(zip(mf.blocks.index.to_numpy(), vec_all))
            vec_on_raw = np.array([raw_bn_to_vec.get(bn, np.nan) for bn in raw["block_number"].to_numpy()])

            def _pred_one(hist_df: pd.DataFrame) -> float:
                f = build_features(prepare_blocks(hist_df), windows=tuple(cfg["features"]["windows"]))
                x = f.iloc[[-1]].to_numpy(dtype=np.float32)
                return float(np.exp(m_k3.predict(x)[0] + corr_k3))

            trunc_check = strict_truncation_check(raw, sample_positions, _pred_one, vec_on_raw, rtol=1e-3)
            log.info("Strict truncation check: %d/%d matched",
                     sum(r["match"] for r in trunc_check), len(trunc_check))

        summary["by_percentile"][pct_str] = {
            "metrics": pct_metrics,
            "replay": replay_tables,
            "truncation_check": trunc_check,
        }

    # --- Plots (primary threshold percentile) ---
    p_metrics = pd.DataFrame(summary["by_percentile"][str(primary_pct)]["metrics"])
    summary["plots"] = generate_plots(plots_dir, p_metrics, primary_rows_for_plots.get("k3_p95"), mf.blocks, test_mask)

    # Also store recent congestion history (last 200 blocks) for the dashboard
    tail = mf.blocks.iloc[-200:]
    summary["recent_congestion"] = [
        {
            "block_number": int(bn),
            "timestamp": str(row["block_timestamp"]),
            "base_fee_gwei": float(row["base_fee_per_gas_wei"]) / GWEI if pd.notna(row["base_fee_per_gas_wei"]) else None,
            "p10_tip_gwei": float(row["p10_tip_wei"]) / GWEI if pd.notna(row["p10_tip_wei"]) else None,
            "p50_tip_gwei": float(row["p50_tip_wei"]) / GWEI if pd.notna(row["p50_tip_wei"]) else None,
            "block_fullness": float(row["block_fullness"]) if pd.notna(row["block_fullness"]) else None,
        }
        for bn, row in tail.iterrows()
    ]

    (ARTIFACT_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_evaluation_md(summary, primary_pct)
    log.info("Wrote EVALUATION.md and %s", ARTIFACT_DIR / "evaluation_summary.json")
    return 0


def generate_plots(plots_dir, p_metrics: pd.DataFrame, k3_p95: dict | None, blocks: pd.DataFrame, test_mask) -> list[str]:
    paths = []

    # 1. Calibration curves (nominal vs empirical coverage by horizon)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0.45, 1.0], [0.45, 1.0], "k--", label="Ideal calibration")
    for pol, style in [("lgbm_calibrated", "-o"), ("lgbm_raw", "--s"), ("baseline_b_empirical", ":^")]:
        sub = p_metrics[(p_metrics["policy"] == pol) & (p_metrics["horizon"] == 3)].sort_values("probability")
        if not sub.empty:
            ax.plot(sub["probability"], sub["coverage"], style, label=f"{pol} (k=3)")
    ax.set_xlabel("Nominal probability")
    ax.set_ylabel("Empirical test coverage (proxy)")
    ax.set_title("Calibration Curve (k = 3 blocks, held-out test split)")
    ax.legend(); ax.grid(alpha=0.3)
    p1 = plots_dir / "calibration_curve.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight"); plt.close(fig)
    paths.append(str(p1.relative_to(REPO_ROOT)))

    # 2. Model vs baseline comparison (pinball loss & mean fee at k=3, p=0.95)
    sub = p_metrics[(p_metrics["horizon"] == 3) & (p_metrics["probability"] == 0.95)]
    if not sub.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].bar(sub["policy"], sub["pinball_log"])
        axes[0].set_title("Pinball Loss (log space, k=3, p=0.95)"); axes[0].tick_params(axis="x", rotation=20)
        axes[1].bar(sub["policy"], sub["coverage"])
        axes[1].axhline(0.95, color="r", linestyle="--", label="Target 0.95")
        axes[1].set_title("Empirical Coverage (k=3, p=0.95)"); axes[1].tick_params(axis="x", rotation=20); axes[1].legend()
        p2 = plots_dir / "model_vs_baseline.png"
        fig.savefig(p2, dpi=150, bbox_inches="tight"); plt.close(fig)
        paths.append(str(p2.relative_to(REPO_ROOT)))

    # 3. High congestion performance
    hc_rows = []
    for _, r in sub.iterrows():
        if isinstance(r.get("congested"), dict):
            hc_rows.append({"policy": r["policy"], "coverage": r["congested"]["coverage"],
                            "mean_rec_gwei": r["congested"]["mean_rec_gwei"]})
    if hc_rows:
        hdf = pd.DataFrame(hc_rows)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].bar(hdf["policy"], hdf["coverage"]); axes[0].axhline(0.95, color="r", linestyle="--")
        axes[0].set_title("High-Congestion Coverage (top 5%, k=3, p=0.95)"); axes[0].tick_params(axis="x", rotation=20)
        axes[1].bar(hdf["policy"], hdf["mean_rec_gwei"])
        axes[1].set_title("High-Congestion Mean Tip (Gwei, k=3, p=0.95)"); axes[1].tick_params(axis="x", rotation=20)
        p3 = plots_dir / "high_congestion.png"
        fig.savefig(p3, dpi=150, bbox_inches="tight"); plt.close(fig)
        paths.append(str(p3.relative_to(REPO_ROOT)))

    if k3_p95:
        # 4. Predicted vs actual proxy thresholds (last 1000 test blocks)
        sl = slice(-1000, None)
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(k3_p95["target_gwei"][sl], label="Actual proxy target (k=3)", alpha=0.6, linewidth=0.8)
        ax.plot(k3_p95["lgbm_cal_gwei"][sl], label="LightGBM calibrated (p=0.95)", alpha=0.85, linewidth=1.0)
        ax.set_yscale("log"); ax.set_ylabel("Priority fee (Gwei, log)"); ax.set_xlabel("Recent test blocks")
        ax.set_title("Predicted vs Actual Proxy Threshold (k=3, p=0.95)")
        ax.legend(); ax.grid(alpha=0.3)
        p4 = plots_dir / "predicted_vs_actual.png"
        fig.savefig(p4, dpi=150, bbox_inches="tight"); plt.close(fig)
        paths.append(str(p4.relative_to(REPO_ROOT)))

        # 5. Fee distribution
        fig, ax = plt.subplots(figsize=(8, 4.5))
        t_pos = k3_p95["target_gwei"][np.isfinite(k3_p95["target_gwei"]) & (k3_p95["target_gwei"] > 0)]
        r_pos = k3_p95["lgbm_cal_gwei"][np.isfinite(k3_p95["lgbm_cal_gwei"]) & (k3_p95["lgbm_cal_gwei"] > 0)]
        ax.hist(np.log10(t_pos), bins=60, alpha=0.5, density=True, label="Actual target (log10 Gwei)")
        ax.hist(np.log10(r_pos), bins=60, alpha=0.5, density=True, label="Calibrated LightGBM (log10 Gwei)")
        ax.set_xlabel("log10(Gwei)"); ax.set_title("Tip Distribution (Test Split, k=3, p=0.95)")
        ax.legend(); ax.grid(alpha=0.3)
        p5 = plots_dir / "fee_distribution.png"
        fig.savefig(p5, dpi=150, bbox_inches="tight"); plt.close(fig)
        paths.append(str(p5.relative_to(REPO_ROOT)))

    # 6. Block congestion over time (hourly median base fee & fullness)
    b = blocks.loc[blocks["row_missing"] == 0, ["block_timestamp", "base_fee_per_gas_wei", "block_fullness"]].copy()
    b["base_fee_gwei"] = pd.to_numeric(b["base_fee_per_gas_wei"], errors="coerce") / GWEI
    hourly = b.set_index("block_timestamp")[["base_fee_gwei", "block_fullness"]].resample("6h").median()
    fig, ax1 = plt.subplots(figsize=(11, 4.5))
    ax1.plot(hourly.index, hourly["base_fee_gwei"], color="tab:blue", label="Base fee (6h median, Gwei)")
    ax1.set_yscale("log"); ax1.set_ylabel("Base fee (Gwei)", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(hourly.index, hourly["block_fullness"], color="tab:orange", alpha=0.5, label="Block fullness (6h median)")
    ax2.set_ylabel("Block fullness", color="tab:orange")
    ax1.set_title("Ethereum Congestion Over Extraction Period")
    p6 = plots_dir / "congestion_over_time.png"
    fig.savefig(p6, dpi=150, bbox_inches="tight"); plt.close(fig)
    paths.append(str(p6.relative_to(REPO_ROOT)))
    return paths


def write_evaluation_md(summary: dict, primary_pct: int) -> None:
    L = [
        "# TipBound — Model Evaluation Report",
        "",
        f"Generated at `{summary['generated_at']}` for model version `{summary['model_version']}`.",
        f"Held-out test split: blocks `{summary['test_split']['block_start']:,}`–`{summary['test_split']['block_end_inclusive']:,}` "
        f"({summary['test_split']['ts_start']} to {summary['test_split']['ts_end']}).",
        "",
        "> **Statistical Limitation**: All inclusion targets are constructed as a historical **proxy** from confirmed "
        "blockchain transactions (per-block `p10` or `p25` of positive tips). Confirmed tables do not observe the "
        "historical mempool, private order flow, or block builder policies. Empirical coverage below measures proxy "
        "threshold clearance, **not** guaranteed real-world confirmation.",
        "",
        f"## Primary Threshold Proxy (`p{primary_pct}` of positive tips)",
        "",
        "| Horizon (k) | Nominal p | Policy | Coverage | Gap | Pinball (log) | Mean Tip (Gwei) | Matched-Cov Mean (Gwei) | Top-5% Congested Cov |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in summary["by_percentile"][str(primary_pct)]["metrics"]:
        hc_cov = f"{m['congested']['coverage']:.4f}" if isinstance(m.get("congested"), dict) else "–"
        L.append(
            f"| {m['horizon']} | {m['probability']:.2f} | `{m['policy']}` | {m['coverage']:.4f} | "
            f"{m['coverage_gap']:+.4f} | {m['pinball_log']:.5f} | {m['mean_rec_gwei']:.4f} | "
            f"{m['matched_coverage_mean_gwei']:.4f} | {hc_cov} |"
        )

    L += ["", "## Historical Replay Simulator (k=3, p=0.95, proxy inclusion)", "",
          "| Policy | Submissions | Proxy Success | Mean Tip (Gwei) | Mean Ref Total (ETH) | Congested Success |",
          "|---|---:|---:|---:|---:|---:|"]
    for row in summary["by_percentile"][str(primary_pct)]["replay"].get("k3_p95", []):
        L.append(
            f"| `{row['policy']}` | {row['submissions']:,} | {row['proxy_success_rate']:.4f} | "
            f"{row['mean_tip_gwei']:.4f} | {row['mean_total_fee_eth_ref_gas']:.6f} | "
            f"{row['congested_success_rate']:.4f} |"
        )

    tc = summary["by_percentile"][str(primary_pct)].get("truncation_check", [])
    if tc:
        L += ["", f"## Replay Leakage Verification", "",
              f"Strict truncation check (recomputing features from prefix `raw[:t+1]` only): "
              f"**{sum(r['match'] for r in tc)}/{len(tc)}** matched within `rtol=1e-3`."]

    # Secondary threshold percentile if present
    for pct_str, entry in summary["by_percentile"].items():
        if int(pct_str) == primary_pct:
            continue
        L += ["", f"## Alternative Threshold Proxy (`p{pct_str}` of positive tips)", "",
              "| Horizon (k) | Nominal p | Policy | Coverage | Pinball (log) | Mean Tip (Gwei) |",
              "|---:|---:|---|---:|---:|---:|"]
        for m in entry["metrics"]:
            if m["policy"] in ("lgbm_calibrated", "baseline_b_empirical"):
                L.append(f"| {m['horizon']} | {m['probability']:.2f} | `{m['policy']}` | "
                         f"{m['coverage']:.4f} | {m['pinball_log']:.5f} | {m['mean_rec_gwei']:.4f} |")

    L += ["", "## Generated Plots", ""] + [f"- `{p}`" for p in summary["plots"]] + [""]
    (REPO_ROOT / "EVALUATION.md").write_text("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
