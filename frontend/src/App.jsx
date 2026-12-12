import React, { useEffect, useMemo, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE || "/api";

const ASSETS = [
  { id: "ETH", label: "ETH", sub: "Native transfer" },
  { id: "USDT", label: "USDT", sub: "ERC-20 token" },
  { id: "USDC", label: "USDC", sub: "ERC-20 token" },
];

const HORIZONS = [
  { blocks: 1, label: "1 block", eta: "~12 sec" },
  { blocks: 3, label: "3 blocks", eta: "~36 sec" },
  { blocks: 10, label: "10 blocks", eta: "~2 min" },
];

const PROBABILITIES = [
  { value: 0.5, label: "50%", desc: "Standard" },
  { value: 0.9, label: "90%", desc: "High" },
  { value: 0.95, label: "95%", desc: "Urgent" },
];

function formatGwei(val) {
  if (val == null || !Number.isFinite(val)) return "—";
  if (val === 0) return "0 Gwei";
  if (val >= 10) return `${val.toFixed(2)} Gwei`;
  if (val >= 0.1) return `${val.toFixed(4)} Gwei`;
  if (val >= 0.001) return `${val.toFixed(5)} Gwei`;
  return `${val.toFixed(6)} Gwei`;
}

function formatEth(val) {
  if (val == null || !Number.isFinite(val)) return "—";
  if (val >= 0.001) return `${val.toFixed(5)} ETH`;
  return `${val.toFixed(7)} ETH`;
}

function formatWei(wei) {
  if (wei == null || !Number.isFinite(wei)) return "";
  return `${Math.round(wei).toLocaleString()} wei`;
}

function friendlyPolicyName(code) {
  if (code === "lgbm_calibrated") return { name: "TipBound (Calibrated)", highlight: true };
  if (code === "lgbm_raw") return { name: "TipBound (Uncalibrated)", highlight: false };
  if (code.startsWith("baseline_a_wallet")) return { name: "Standard Wallet Heuristic", highlight: false };
  if (code === "baseline_b_empirical") return { name: "Rolling Historical Quantile", highlight: false };
  return { name: code, highlight: false };
}

function SparklineCard({ data, valueKey, title, subtitle, unit, formatter, strokeColor }) {
  const [hoverIdx, setHoverIdx] = useState(null);
  const pts = useMemo(
    () => (data || []).filter((d) => d[valueKey] != null && Number.isFinite(d[valueKey])),
    [data, valueKey]
  );

  if (pts.length < 2) {
    return (
      <div className="panel chart-panel">
        <div className="panel-head">
          <div>
            <h3>{title}</h3>
            <p className="muted">{subtitle}</p>
          </div>
        </div>
        <div className="empty-state">Waiting for recent block history from backend.</div>
      </div>
    );
  }

  const w = 560;
  const h = 148;
  const padX = 8;
  const padY = 14;
  const vals = pts.map((d) => d[valueKey]);
  const min = Math.min(...vals);
  const max = Math.max(...vals);
  const latest = vals[vals.length - 1];
  const span = max - min || 1;

  const points = pts.map((d, i) => ({
    x: padX + (i / (pts.length - 1)) * (w - 2 * padX),
    y: h - padY - ((d[valueKey] - min) / span) * (h - 2 * padY),
    raw: d,
  }));

  const linePath = points.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const areaPath = `${linePath} L${points[points.length - 1].x.toFixed(1)},${h - padY} L${points[0].x.toFixed(1)},${h - padY} Z`;

  const active = hoverIdx != null ? points[hoverIdx] : null;
  const displayVal = active ? active.raw[valueKey] : latest;

  function onMove(e) {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    setHoverIdx(Math.round(relX * (points.length - 1)));
  }

  return (
    <div className="panel chart-panel">
      <div className="panel-head">
        <div>
          <h3>{title}</h3>
          <p className="muted">
            {active ? `Block #${active.raw.block_number.toLocaleString()}` : subtitle}
          </p>
        </div>
        <div className="chart-readout">
          <span className="mono readout-val">{formatter(displayVal)}</span>
          <span className="muted mono">
            {formatter(min)} – {formatter(max)}
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="chart-svg"
        role="img"
        aria-label={`${title} across last ${pts.length} blocks (${unit})`}
        onMouseMove={onMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        <defs>
          <linearGradient id={`fill-${valueKey}`} x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor={strokeColor} stopOpacity="0.14" />
            <stop offset="100%" stopColor={strokeColor} stopOpacity="0.0" />
          </linearGradient>
        </defs>
        <line x1={padX} y1={h - padY} x2={w - padX} y2={h - padY} className="chart-axis" />
        <path d={areaPath} fill={`url(#fill-${valueKey})`} />
        <path d={linePath} fill="none" stroke={strokeColor} strokeWidth="1.75" strokeLinejoin="round" />
        {active && (
          <>
            <line x1={active.x} y1={padY} x2={active.x} y2={h - padY} className="chart-cursor" />
            <circle cx={active.x} cy={active.y} r="4" fill={strokeColor} stroke="#ffffff" strokeWidth="2" />
          </>
        )}
      </svg>
    </div>
  );
}

export default function App() {
  const [asset, setAsset] = useState("ETH");
  const [horizon, setHorizon] = useState(3);
  const [probability, setProbability] = useState(0.95);

  const [online, setOnline] = useState(null);
  const [overview, setOverview] = useState(null);
  const [liveStatus, setLiveStatus] = useState(null);
  const [liveMetrics, setLiveMetrics] = useState(null);
  const [calStatus, setCalStatus] = useState(null);
  const [rec, setRec] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((r) => r.json())
      .then((d) => setOnline(Boolean(d.models_loaded)))
      .catch(() => setOnline(false));

    fetch(`${API_BASE}/overview`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setOverview(d);
      })
      .catch(() => {});

    fetch(`${API_BASE}/live/status`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setLiveStatus(d);
      })
      .catch(() => {});

    fetch(`${API_BASE}/live/metrics`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setLiveMetrics(d);
      })
      .catch(() => {});

    fetch(`${API_BASE}/calibration/status`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setCalStatus(d);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (online === false) return;
    let cancelled = false;
    setLoading(true);
    setError(null);

    fetch(`${API_BASE}/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        chain: "ethereum",
        asset,
        confirmation_horizon: horizon,
        desired_probability: probability,
      }),
    })
      .then(async (resp) => {
        const data = await resp.json();
        if (cancelled) return;
        if (!resp.ok) {
          setRec(null);
          setError(data.detail || `Request failed (${resp.status})`);
        } else {
          setRec(data);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setRec(null);
          setError(`Unable to reach estimation service: ${err.message}`);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [online, asset, horizon, probability]);

  const comparisonRows = useMemo(() => {
    const all = (overview?.metrics || []).filter(
      (m) => m.horizon === horizon && Math.abs(m.probability - probability) < 1e-6
    );
    const order = ["lgbm_calibrated", "baseline_b_empirical", "baseline_a_wallet_p25", "baseline_a_wallet_p50", "baseline_a_wallet_p75", "lgbm_raw"];
    return [...all].sort((a, b) => {
      const ia = order.indexOf(a.policy);
      const ib = order.indexOf(b.policy);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
  }, [overview, horizon, probability]);

  const calibratedRow = comparisonRows.find((r) => r.policy === "lgbm_calibrated");
  const walletRow = comparisonRows.find((r) => r.policy.startsWith("baseline_a_wallet"));
  const horizonMeta = HORIZONS.find((h) => h.blocks === horizon);

  const aciLiveState = useMemo(() => {
    const states = calStatus?.live_states || [];
    return (
      states.find(
        (s) =>
          s.threshold_percentile === (overview?.primary_threshold_percentile || 10) &&
          s.horizon === horizon &&
          Math.abs(s.nominal_probability - probability) < 1e-6
      ) || null
    );
  }, [calStatus, overview, horizon, probability]);

  const aciWalkforwardRow = useMemo(() => {
    const pctKey = String(overview?.primary_threshold_percentile || 10);
    const rows = calStatus?.walkforward_benchmark?.by_percentile?.[pctKey]?.metrics || [];
    return (
      rows.find(
        (m) =>
          m.policy === "lgbm_adaptive_conformal" &&
          m.horizon === horizon &&
          Math.abs(m.probability - probability) < 1e-6
      ) || null
    );
  }, [calStatus, overview, horizon, probability]);

  const sourceBadge =
    rec?.inference_source === "live_rpc"
      ? { label: "Live RPC", cls: "source-live" }
      : rec?.inference_source === "explicit_features"
      ? { label: "Custom Input", cls: "source-hist" }
      : { label: "Historical Benchmark", cls: "source-hist" };

  return (
    <div className="page">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true" />
          <div>
            <h1>TipBound</h1>
            <p className="tagline">Calibrated Ethereum priority-fee estimates without wallet overpayment.</p>
          </div>
        </div>
        <div className={`status-pill ${online ? "live" : online === false ? "offline" : ""}`}>
          <span className="status-dot" aria-hidden="true" />
          <span>{online ? "Ethereum Mainnet · Ready" : online === false ? "Service Offline" : "Connecting…"}</span>
        </div>
      </header>

      <main className="main">
        <section className="workspace" aria-label="Fee calculator">
          <div className="panel controls-panel">
            <div className="control-group">
              <div className="control-label">
                <span>Network</span>
                <span className="muted">Bitcoin &amp; Tron planned</span>
              </div>
              <div className="network-pill">
                <span className="net-dot" aria-hidden="true" />
                <span>Ethereum Mainnet</span>
                <span className="net-tag">EIP-1559</span>
              </div>
            </div>

            <div className="control-group">
              <div className="control-label">
                <span>Asset</span>
                <span className="muted">Shared gas market</span>
              </div>
              <div className="segmented cols-3" role="radiogroup" aria-label="Asset">
                {ASSETS.map((a) => (
                  <button
                    key={a.id}
                    type="button"
                    role="radio"
                    aria-checked={asset === a.id}
                    className={`seg-btn ${asset === a.id ? "active" : ""}`}
                    onClick={() => setAsset(a.id)}
                  >
                    <span className="seg-title">{a.label}</span>
                    <span className="seg-sub">{a.sub}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="control-group">
              <div className="control-label">
                <span>Confirmation Window</span>
                <span className="muted">Target wait time</span>
              </div>
              <div className="segmented cols-3" role="radiogroup" aria-label="Confirmation horizon">
                {HORIZONS.map((h) => (
                  <button
                    key={h.blocks}
                    type="button"
                    role="radio"
                    aria-checked={horizon === h.blocks}
                    className={`seg-btn ${horizon === h.blocks ? "active" : ""}`}
                    onClick={() => setHorizon(h.blocks)}
                  >
                    <span className="seg-title">{h.label}</span>
                    <span className="seg-sub">{h.eta}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="control-group">
              <div className="control-label">
                <span>Inclusion Confidence</span>
                <span className="muted">Calibrated probability</span>
              </div>
              <div className="segmented cols-3" role="radiogroup" aria-label="Target probability">
                {PROBABILITIES.map((p) => (
                  <button
                    key={p.value}
                    type="button"
                    role="radio"
                    aria-checked={probability === p.value}
                    className={`seg-btn ${probability === p.value ? "active" : ""}`}
                    onClick={() => setProbability(p.value)}
                  >
                    <span className="seg-title">{p.label}</span>
                    <span className="seg-sub">{p.desc}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="panel result-panel">
            {error && <div className="inline-error" role="alert">{error}</div>}

            {!rec && !error && (
              <div className="skeleton-wrap" aria-busy="true">
                <div className="skeleton sk-lg" />
                <div className="skeleton sk-md" />
                <div className="skeleton sk-row" />
              </div>
            )}

            {rec && (
              <>
                <div className={`hero-readout ${loading ? "dim" : ""}`}>
                  <div className="hero-eyebrow">
                    <span className="eyebrow-left">
                      <span>Recommended Priority Fee (Tip)</span>
                      <span className={`source-tag ${sourceBadge.cls}`}>{sourceBadge.label}</span>
                    </span>
                    {rec.reference_block_number && (
                      <span className="muted mono">Ref block #{rec.reference_block_number.toLocaleString()}</span>
                    )}
                  </div>
                  <div className="hero-value mono">{formatGwei(rec.recommended_priority_fee_gwei)}</div>
                  <p className="hero-caption">
                    <span className="mono">{formatWei(rec.recommended_priority_fee_wei)}</span> · Minimum calibrated tip
                    for a <strong>{Math.round(rec.target_probability * 100)}%</strong> chance to clear within{" "}
                    <strong>
                      {rec.confirmation_horizon} {rec.confirmation_horizon === 1 ? "block" : "blocks"}
                    </strong>{" "}
                    ({horizonMeta?.eta}) on a {rec.asset} transfer.
                  </p>
                </div>

                <div className="breakdown">
                  <div className="breakdown-item">
                    <span className="b-label">Next Base Fee</span>
                    <strong className="b-value mono">{formatGwei(rec.computed_next_base_fee_gwei)}</strong>
                    <span className="b-note">
                      Current {formatGwei(rec.current_base_fee_gwei)} · exact EIP-1559 step
                    </span>
                  </div>
                  <div className="breakdown-item">
                    <span className="b-label">Suggested Max Fee</span>
                    <strong className="b-value mono">{formatGwei(rec.suggested_max_fee_per_gas_gwei)}</strong>
                    <span className="b-note">
                      Covers worst-case base fee rise over {rec.confirmation_horizon}{" "}
                      {rec.confirmation_horizon === 1 ? "block" : "blocks"}
                    </span>
                  </div>
                  <div className="breakdown-item">
                    <span className="b-label">Est. Total Cost ({rec.asset})</span>
                    <strong className="b-value mono">{formatEth(rec.estimated_total_cost_eth)}</strong>
                    <span className="b-note">
                      {rec.estimated_gas_used.toLocaleString()} gas · measured on-chain (7d)
                    </span>
                  </div>
                </div>

                <div className="calibration-note">
                  <span className="cal-badge">Verified Calibration</span>
                  <span>
                    Tested on <strong>{rec.calibration.calibration_samples.toLocaleString()}</strong> held-out blocks
                    {rec.calibration.empirical_test_coverage != null && (
                      <>
                        {" "}
                        — achieved{" "}
                        <strong className="mono">
                          {(rec.calibration.empirical_test_coverage * 100).toFixed(2)}%
                        </strong>{" "}
                        coverage at the {Math.round(rec.calibration.nominal_probability * 100)}% target.
                      </>
                    )}
                  </span>
                </div>
              </>
            )}
          </div>
        </section>

        <section className="section-block" aria-label="Live network and adaptive calibration status">
          <div className="section-head">
            <div>
              <h2>Live Network &amp; Adaptive Calibration</h2>
              <p className="muted">
                Real-time Ethereum RPC ingestion state and online conformal adaptation diagnostics.
              </p>
            </div>
          </div>
          <div className="charts-grid">
            <div className="panel ops-panel">
              <div className="panel-head">
                <div>
                  <h3>Live Network Status</h3>
                  <p className="muted">
                    Mode: <strong className="mono">{liveStatus?.active_inference_source || "historical"}</strong>
                  </p>
                </div>
                <span
                  className={`source-tag ${
                    liveStatus?.rpc_connected && !liveStatus?.stale ? "source-live" : "source-hist"
                  }`}
                >
                  {liveStatus?.rpc_connected && !liveStatus?.stale
                    ? "RPC Connected"
                    : liveStatus?.enabled
                    ? "RPC Unavailable / Stale"
                    : "Historical Snapshot"}
                </span>
              </div>
              <dl className="kv-grid">
                <div>
                  <dt>Latest Live Block</dt>
                  <dd className="mono">
                    {liveStatus?.latest_block != null ? `#${liveStatus.latest_block.toLocaleString()}` : "Not connected"}
                  </dd>
                </div>
                <div>
                  <dt>Feature Buffer</dt>
                  <dd className="mono">
                    {liveStatus
                      ? `${liveStatus.buffer_size} / ${liveStatus.min_ready_blocks} (${
                          liveStatus.buffer_ready ? "ready" : "warming"
                        })`
                      : "—"}
                  </dd>
                </div>
                <div>
                  <dt>Live Base Fee</dt>
                  <dd className="mono">
                    {liveMetrics?.current_base_fee_gwei != null ? formatGwei(liveMetrics.current_base_fee_gwei) : "Unavailable"}
                  </dd>
                </div>
                <div>
                  <dt>Live Utilization</dt>
                  <dd className="mono">
                    {liveMetrics?.block_fullness != null ? `${(liveMetrics.block_fullness * 100).toFixed(1)}%` : "Unavailable"}
                  </dd>
                </div>
                <div>
                  <dt>Data Freshness</dt>
                  <dd className="mono">
                    {liveStatus?.data_freshness_seconds != null ? `${liveStatus.data_freshness_seconds}s ago` : "—"}
                  </dd>
                </div>
                <div>
                  <dt>Last Collected</dt>
                  <dd className="mono">
                    {liveStatus?.last_collected_at ? liveStatus.last_collected_at.slice(11, 19) + " UTC" : "—"}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="panel ops-panel">
              <div className="panel-head">
                <div>
                  <h3>Adaptive Calibration ({horizon}b · {Math.round(probability * 100)}%)</h3>
                  <p className="muted">
                    {aciLiveState && aciLiveState.matured_observations > 0
                      ? "Online delayed-outcome feedback active"
                      : "Showing historical walk-forward benchmark (0 live matured outcomes)"}
                  </p>
                </div>
                <span className={`source-tag ${calStatus?.adaptive_enabled ? "source-live" : "source-hist"}`}>
                  {calStatus?.adaptive_enabled ? "ACI Enabled" : "Static Active"}
                </span>
              </div>
              <dl className="kv-grid">
                <div>
                  <dt>Requested Coverage</dt>
                  <dd className="mono">{(probability * 100).toFixed(0)}%</dd>
                </div>
                <div>
                  <dt>Recent Empirical Cov.</dt>
                  <dd className="mono">
                    {aciLiveState?.rolling_empirical_coverage != null
                      ? `${(aciLiveState.rolling_empirical_coverage * 100).toFixed(2)}%`
                      : aciWalkforwardRow?.coverage != null
                      ? `${(aciWalkforwardRow.coverage * 100).toFixed(2)}% (WF)`
                      : "—"}
                  </dd>
                </div>
                <div>
                  <dt>Static Correction</dt>
                  <dd className="mono">
                    {aciLiveState
                      ? aciLiveState.initial_static_correction.toFixed(4)
                      : aciWalkforwardRow?.initial_static_correction != null
                      ? aciWalkforwardRow.initial_static_correction.toFixed(4)
                      : "—"}
                  </dd>
                </div>
                <div>
                  <dt>Adaptive Correction</dt>
                  <dd className="mono">
                    {aciLiveState
                      ? aciLiveState.current_adaptive_correction.toFixed(4)
                      : aciWalkforwardRow?.final_adaptive_correction != null
                      ? aciWalkforwardRow.final_adaptive_correction.toFixed(4)
                      : "—"}
                  </dd>
                </div>
                <div>
                  <dt>Matured Outcomes</dt>
                  <dd className="mono">
                    {aciLiveState && aciLiveState.matured_observations > 0
                      ? aciLiveState.matured_observations.toLocaleString()
                      : aciWalkforwardRow?.matured_updates != null
                      ? `${aciWalkforwardRow.matured_updates.toLocaleString()} (WF)`
                      : "0"}
                  </dd>
                </div>
                <div>
                  <dt>Miscoverage Status</dt>
                  <dd className="mono">
                    {aciLiveState?.deterioration_alert
                      ? "Alert: Drift"
                      : aciLiveState?.rolling_miscoverage != null
                      ? `${(aciLiveState.rolling_miscoverage * 100).toFixed(2)}%`
                      : aciWalkforwardRow?.coverage != null
                      ? `${((1 - aciWalkforwardRow.coverage) * 100).toFixed(2)}% (WF)`
                      : "—"}
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        </section>

        <section className="section-block" aria-label="Recent Ethereum network conditions">
          <div className="section-head">
            <h2>Recent Network Conditions</h2>
            <p className="muted">Hover over either chart to inspect individual blocks from the latest 200-block window.</p>
          </div>
          <div className="charts-grid">
            <SparklineCard
              data={overview?.recent_congestion}
              valueKey="base_fee_gwei"
              title="Base Fee"
              subtitle="Protocol fee per gas (last 200 blocks)"
              unit="Gwei"
              formatter={(v) => formatGwei(v)}
              strokeColor="#0F766E"
            />
            <SparklineCard
              data={overview?.recent_congestion}
              valueKey="block_fullness"
              title="Block Utilization"
              subtitle="Gas used vs block limit (50% is EIP-1559 target)"
              unit="%"
              formatter={(v) => `${(v * 100).toFixed(1)}%`}
              strokeColor="#B45309"
            />
          </div>
        </section>

        <section className="section-block" aria-label="Historical benchmark comparison">
          <div className="section-head">
            <div>
              <h2>Backtest Performance ({horizon} {horizon === 1 ? "block" : "blocks"} · {Math.round(probability * 100)}% target)</h2>
              <p className="muted">
                Evaluated on unseen chronological Ethereum blocks — comparing calibrated estimates against standard wallet heuristics.
              </p>
            </div>
            {calibratedRow && walletRow && walletRow.mean_rec_gwei > calibratedRow.mean_rec_gwei && (
              <div className="savings-note">
                Avg tip vs wallet heuristic:{" "}
                <strong className="mono">
                  {formatGwei(calibratedRow.mean_rec_gwei)} vs {formatGwei(walletRow.mean_rec_gwei)}
                </strong>
              </div>
            )}
          </div>

          <div className="panel table-panel">
            {comparisonRows.length === 0 ? (
              <div className="empty-state">Historical evaluation data is not available yet.</div>
            ) : (
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Strategy</th>
                      <th className="num">Coverage Achieved</th>
                      <th className="num">Target Gap</th>
                      <th className="num">Avg Priority Fee</th>
                      <th className="num">Top-5% Congestion Cov.</th>
                    </tr>
                  </thead>
                  <tbody>
                    {comparisonRows.map((m) => {
                      const { name, highlight } = friendlyPolicyName(m.policy);
                      const gapPct = m.coverage_gap * 100;
                      return (
                        <tr key={m.policy} className={highlight ? "row-highlight" : ""}>
                          <td>
                            <span className="strategy-name">{name}</span>
                          </td>
                          <td className="num mono">{(m.coverage * 100).toFixed(2)}%</td>
                          <td className="num mono">
                            {gapPct >= 0 ? `+${gapPct.toFixed(2)}%` : `${gapPct.toFixed(2)}%`}
                          </td>
                          <td className="num mono">{formatGwei(m.mean_rec_gwei)}</td>
                          <td className="num mono">
                            {m.congested ? `${(m.congested.coverage * 100).toFixed(2)}%` : "—"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>
      </main>

      <footer className="footer">
        <p>
          <strong>Read-only analytics.</strong> Estimates target a historical confirmed-block inclusion proxy rather than
          live mempool state. Private order flow, MEV bundles, and block-builder policies are not observable on-chain;
          confirmation is never guaranteed.
        </p>
      </footer>
    </div>
  );
}
