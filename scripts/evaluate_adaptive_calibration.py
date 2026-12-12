#!/usr/bin/env python
"""Run prequential walk-forward validation for Adaptive Conformal Inference (ACI) on the held-out test split.

Preserves EVALUATION.md untouched. Writes:
  - artifacts/ethereum/aci_walkforward_summary.json
  - artifacts/ethereum/plots/aci_*.png
  - docs/ADAPTIVE_CALIBRATION_EVALUATION.md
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

from chainfee.config import ARTIFACT_DIR, DOCS_DIR, REPO_ROOT, load_pipeline_config
from chainfee.data.io import load_blocks
from chainfee.evaluation.metrics import evaluate_policy
from chainfee.evaluation.walkforward import rolling_coverage_series, run_walkforward_aci
from chainfee.models.baselines import baseline_empirical, baseline_wallet
from chainfee.models.dataset import build_model_frame

log = logging.getLogger("aci_eval")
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
    acfg = cfg.get("adaptive_calibration", {})
    eta = float(acfg.get("step_size", 0.05))
    min_c = acfg.get("min_correction", -6.0)
    max_c = acfg.get("max_correction", 6.0)

    registry = json.loads(reg_path.read_text())
    raw = load_blocks()
    mf = build_model_frame(raw, cfg)

    test_split = mf.splits["test"]
    observed = mf.blocks["row_missing"].to_numpy() == 0
    test_mask = test_split.mask(mf.n) & observed
    block_nums_test = mf.blocks.index.to_numpy()[test_mask]

    bf_all = pd.to_numeric(mf.blocks["base_fee_per_gas_wei"], errors="coerce").to_numpy(dtype=float)
    hc_q = cfg["evaluation"]["high_congestion_quantile"]
    bf_thresh = float(np.nanquantile(bf_all[test_mask], hc_q))
    congested_test = bf_all[test_mask] >= bf_thresh

    wallet_map = {float(k): int(v) for k, v in cfg["baselines"]["wallet_percentile_map"].items()}
    wallet_window = cfg["baselines"]["wallet_window"]
    emp_window = cfg["baselines"]["empirical_window"]
    primary_pct = cfg["labels"]["threshold_percentile"]

    plots_dir = ARTIFACT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_version": registry["model_version"],
        "test_split": registry["splits"]["test"],
        "aci_step_size": eta,
        "min_correction": min_c,
        "max_correction": max_c,
        "high_congestion_base_fee_gwei_threshold": bf_thresh / GWEI,
        "by_percentile": {},
        "sensitivity": [],
        "plots": [],
    }

    plot_series = {}

    for pct_str, pct_entry in registry["by_percentile"].items():
        pct = int(pct_str)
        preds_df = pd.read_parquet(ARTIFACT_DIR / f"thr{pct}" / "predictions.parquet")
        rows = []

        for k in cfg["labels"]["horizons"]:
            target_series = mf.targets[(pct, k)]
            target_test = target_series.to_numpy()[test_mask]

            for p in cfg["labels"]["quantiles"]:
                name = f"lgbm_k{k}_{qtag(p)}"
                m_info = pct_entry["models"][name]
                static_corr = float(m_info["calibration"]["correction"])
                raw_log = preds_df[f"pred_k{k}_{qtag(p)}"].to_numpy(dtype=float)[test_mask]

                wf = run_walkforward_aci(
                    block_nums_test,
                    raw_log,
                    target_test,
                    initial_delta=static_corr,
                    nominal_p=p,
                    horizon=k,
                    eta=eta,
                    min_correction=min_c,
                    max_correction=max_c,
                )

                wpct = wallet_map.get(p, 50)
                policies = {
                    "lgbm_raw": np.exp(raw_log),
                    "lgbm_static_conformal": np.exp(raw_log + static_corr),
                    "lgbm_adaptive_conformal": np.exp(wf.pred_log),
                    "baseline_b_empirical": baseline_empirical(target_series, k, p, emp_window).to_numpy()[test_mask],
                    f"baseline_a_wallet_p{wpct}": baseline_wallet(mf.blocks, wpct, wallet_window).to_numpy()[test_mask],
                }

                for pol_name, rec_wei in policies.items():
                    ev = evaluate_policy(rec_wei, target_test, p, congested=congested_test)
                    rc = rolling_coverage_series(rec_wei, target_test, window=1000)
                    valid_rc = rc[np.isfinite(rc)]
                    ev.update({
                        "threshold_percentile": pct,
                        "horizon": k,
                        "probability": p,
                        "policy": pol_name,
                        "rolling_cov_mean": float(np.mean(valid_rc)) if len(valid_rc) else None,
                        "rolling_cov_min": float(np.min(valid_rc)) if len(valid_rc) else None,
                        "rolling_cov_std": float(np.std(valid_rc)) if len(valid_rc) else None,
                    })
                    if pol_name == "lgbm_adaptive_conformal":
                        ev["initial_static_correction"] = static_corr
                        ev["final_adaptive_correction"] = float(wf.delta_trace[-1])
                        ev["delta_min"] = float(np.min(wf.delta_trace))
                        ev["delta_max"] = float(np.max(wf.delta_trace))
                        ev["matured_updates"] = wf.matured_count
                        ev["clip_count"] = wf.clip_count
                    rows.append(ev)

                if pct == primary_pct and k == 3 and p == 0.95:
                    plot_series["k3_p95"] = {
                        "blocks": block_nums_test,
                        "static_rc": rolling_coverage_series(policies["lgbm_static_conformal"], target_test, 1000),
                        "adaptive_rc": rolling_coverage_series(policies["lgbm_adaptive_conformal"], target_test, 1000),
                        "delta_trace": wf.delta_trace,
                        "static_corr": static_corr,
                        "nominal": p,
                    }
                    # Sensitivity: eta in {0.02, 0.05, 0.10} and unbounded vs bounded
                    for s_eta, bounded in [(0.02, True), (0.05, True), (0.05, False), (0.10, True)]:
                        swf = run_walkforward_aci(
                            block_nums_test, raw_log, target_test,
                            initial_delta=static_corr, nominal_p=p, horizon=k, eta=s_eta,
                            min_correction=min_c if bounded else None,
                            max_correction=max_c if bounded else None,
                        )
                        sev = evaluate_policy(np.exp(swf.pred_log), target_test, p, congested=congested_test)
                        summary["sensitivity"].append({
                            "eta": s_eta, "bounded": bounded, "clip_count": swf.clip_count,
                            "coverage": sev["coverage"], "pinball_log": sev["pinball_log"],
                            "mean_rec_gwei": sev["mean_rec_gwei"],
                            "congested_coverage": sev["congested"]["coverage"],
                        })

        summary["by_percentile"][pct_str] = {"metrics": rows}
        log.info("Finished walk-forward ACI for thr%d (%d metric rows)", pct, len(rows))

    # Plots
    p_df = pd.DataFrame(summary["by_percentile"][str(primary_pct)]["metrics"])
    summary["plots"] = make_plots(plots_dir, p_df, plot_series.get("k3_p95"))

    (ARTIFACT_DIR / "aci_walkforward_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_report(summary, primary_pct)
    log.info("Wrote docs/ADAPTIVE_CALIBRATION_EVALUATION.md and aci_walkforward_summary.json")
    return 0


def make_plots(plots_dir, p_df: pd.DataFrame, k3: dict | None) -> list[str]:
    paths = []

    # 1. Static vs Adaptive coverage across (k, p)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sub_s = p_df[p_df["policy"] == "lgbm_static_conformal"].sort_values(["horizon", "probability"])
    sub_a = p_df[p_df["policy"] == "lgbm_adaptive_conformal"].sort_values(["horizon", "probability"])
    labels = [f"k={int(r.horizon)}\np={r.probability:.2f}" for r in sub_s.itertuples()]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, sub_s["coverage"] - sub_s["probability"], width=w, label="Static Conformal (gap)")
    ax.bar(x + w / 2, sub_a["coverage"] - sub_a["probability"], width=w, label="Adaptive Conformal / ACI (gap)")
    ax.axhline(0.0, color="k", linewidth=0.9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Coverage Gap (Empirical - Nominal)")
    ax.set_title("Static vs Adaptive Conformal Coverage Gap Across All (k, p)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    p1 = plots_dir / "aci_static_vs_adaptive_coverage.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight"); plt.close(fig)
    paths.append(str(p1.relative_to(REPO_ROOT)))

    if k3 is not None:
        step = max(1, len(k3["blocks"]) // 1200)
        b = k3["blocks"][::step]
        # 2. Rolling miscoverage over time (1000-block window)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(b, 1.0 - k3["static_rc"][::step], label="Static conformal rolling miscoverage", alpha=0.8)
        ax.plot(b, 1.0 - k3["adaptive_rc"][::step], label="ACI rolling miscoverage", alpha=0.9)
        ax.axhline(1.0 - k3["nominal"], color="r", linestyle="--", label=f"Target alpha = {1.0 - k3['nominal']:.2f}")
        ax.set_xlabel("Test block number"); ax.set_ylabel("Rolling miscoverage (1000 blocks)")
        ax.set_title("Rolling Miscoverage Over Held-Out Test Split (p10, k=3, p=0.95)")
        ax.legend(); ax.grid(alpha=0.3)
        p2 = plots_dir / "aci_rolling_miscoverage.png"
        fig.savefig(p2, dpi=150, bbox_inches="tight"); plt.close(fig)
        paths.append(str(p2.relative_to(REPO_ROOT)))

        # 3. Adaptive correction delta over time
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.plot(b, k3["delta_trace"][::step], label="Adaptive correction delta(t)")
        ax.axhline(k3["static_corr"], color="k", linestyle="--", label=f"Static correction ({k3['static_corr']:.4f})")
        ax.set_xlabel("Test block number"); ax.set_ylabel("Log-Wei correction")
        ax.set_title("Adaptive Conformal Correction Trajectory Over Time (p10, k=3, p=0.95)")
        ax.legend(); ax.grid(alpha=0.3)
        p3 = plots_dir / "aci_correction_over_time.png"
        fig.savefig(p3, dpi=150, bbox_inches="tight"); plt.close(fig)
        paths.append(str(p3.relative_to(REPO_ROOT)))

    # 4. Mean fee comparison (k=3, p=0.95)
    csub = p_df[(p_df["horizon"] == 3) & (p_df["probability"] == 0.95)]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(csub["policy"], csub["mean_rec_gwei"])
    ax.set_yscale("log"); ax.set_ylabel("Mean recommended tip (Gwei, log)")
    ax.set_title("Mean Priority Fee Comparison (p10, k=3, p=0.95)")
    ax.tick_params(axis="x", rotation=18); ax.grid(axis="y", alpha=0.3)
    p4 = plots_dir / "aci_mean_fee_comparison.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight"); plt.close(fig)
    paths.append(str(p4.relative_to(REPO_ROOT)))

    # 5. High-congestion performance comparison (k=3, p=0.95)
    hc_cov = [r["congested"]["coverage"] if isinstance(r.get("congested"), dict) else np.nan for _, r in csub.iterrows()]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(csub["policy"], hc_cov)
    ax.axhline(0.95, color="r", linestyle="--", label="Target 0.95")
    ax.set_ylabel("Top-5% Congested Coverage")
    ax.set_title("High-Congestion Coverage Comparison (p10, k=3, p=0.95)")
    ax.tick_params(axis="x", rotation=18); ax.legend(); ax.grid(axis="y", alpha=0.3)
    p5 = plots_dir / "aci_high_congestion_comparison.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight"); plt.close(fig)
    paths.append(str(p5.relative_to(REPO_ROOT)))
    return paths


def write_report(summary: dict, primary_pct: int) -> None:
    L = [
        "# Adaptive Conformal Calibration — Historical Walk-Forward Evaluation",
        "",
        f"Generated at `{summary['generated_at']}` using frozen model version `{summary['model_version']}` "
        f"(no retraining). Original static held-out benchmark remains preserved in [EVALUATION.md](../EVALUATION.md).",
        "",
        f"- **Walk-forward window (held-out test split)**: blocks `{summary['test_split']['block_start']:,}`–"
        f"`{summary['test_split']['block_end_inclusive']:,}` ({summary['test_split']['ts_start']} to {summary['test_split']['ts_end']})",
        f"- **ACI step size (`eta`)**: `{summary['aci_step_size']}`",
        f"- **Numerical safety bounds**: `[{summary['min_correction']}, {summary['max_correction']}]` (log-Wei space)",
        f"- **Delayed maturation rule**: outcome for block `t` matures strictly at block `t + k` (zero future leakage)",
        "",
        "> **Proxy Limitation**: Walk-forward online labels use the confirmed-block inclusion-threshold proxy (`p10`/`p25` of positive tips). "
        "ACI adapts to drift in that observed proxy and does not observe pending mempool state or private order flow.",
        "",
        f"## Primary Proxy (`p{primary_pct}`) — Static vs Adaptive Conformal Comparison",
        "",
        "| Horizon | Nominal p | Policy | Coverage | Gap | Pinball (log) | Mean Tip (Gwei) | Rolling Cov Min (1k) | Top-5% Congested Cov |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in summary["by_percentile"][str(primary_pct)]["metrics"]:
        hc = f"{m['congested']['coverage']:.4f}" if isinstance(m.get("congested"), dict) else "–"
        rmin = f"{m['rolling_cov_min']:.4f}" if m.get("rolling_cov_min") is not None else "–"
        L.append(
            f"| {m['horizon']} | {m['probability']:.2f} | `{m['policy']}` | {m['coverage']:.4f} | "
            f"{m['coverage_gap']:+.4f} | {m['pinball_log']:.5f} | {m['mean_rec_gwei']:.4f} | {rmin} | {hc} |"
        )

    L += ["", "## Step-Size & Bounds Sensitivity (`p10`, `k=3`, `p=0.95`)", "",
          "| `eta` | Bounds Active | Clips | Coverage | Pinball (log) | Mean Tip (Gwei) | Top-5% Congested Cov |",
          "|---:|---|---:|---:|---:|---:|---:|"]
    for s in summary["sensitivity"]:
        L.append(
            f"| {s['eta']:.2f} | {s['bounded']} | {s['clip_count']} | {s['coverage']:.4f} | "
            f"{s['pinball_log']:.5f} | {s['mean_rec_gwei']:.4f} | {s['congested_coverage']:.4f} |"
        )

    for pct_str, entry in summary["by_percentile"].items():
        if int(pct_str) == primary_pct:
            continue
        L += ["", f"## Alternative Proxy (`p{pct_str}`) — Static vs Adaptive Conformal", "",
              "| Horizon | Nominal p | Policy | Coverage | Gap | Pinball (log) | Mean Tip (Gwei) | Top-5% Congested Cov |",
              "|---:|---:|---|---:|---:|---:|---:|---:|"]
        for m in entry["metrics"]:
            if m["policy"] in ("lgbm_static_conformal", "lgbm_adaptive_conformal", "baseline_b_empirical"):
                hc = f"{m['congested']['coverage']:.4f}" if isinstance(m.get("congested"), dict) else "–"
                L.append(
                    f"| {m['horizon']} | {m['probability']:.2f} | `{m['policy']}` | {m['coverage']:.4f} | "
                    f"{m['coverage_gap']:+.4f} | {m['pinball_log']:.5f} | {m['mean_rec_gwei']:.4f} | {hc} |"
                )

    L += ["", "## Generated Plots", ""] + [f"- `{p}`" for p in summary["plots"]] + [""]
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "ADAPTIVE_CALIBRATION_EVALUATION.md").write_text("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
