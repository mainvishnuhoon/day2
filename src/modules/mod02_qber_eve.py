"""Module 02: Eavesdropping Signature Analysis, Shor-Preskill Bound & Monte Carlo QBER Sweeps."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import plotly.graph_objects as go
import qiskit

from src.module_contract import validate_module_dict
from src.modules.mod01_bb84 import run_bb84_simulation
from src.shared_theme import PALETTE, apply_swiss_layout, render_plotly, write_self_preview

SHOR_PRESKILL_THRESHOLD: float = 0.11
CALIBRATED_OFFSHORE_NOISE: float = 0.02


def binary_entropy(q: float) -> float:
    """Compute binary Shannon entropy h(q) in bits for q in [0, 1]."""
    q_clamped = float(np.clip(q, 0.0, 1.0))
    if q_clamped <= 0.0 or q_clamped >= 1.0:
        return 0.0
    return -(
        q_clamped * math.log2(q_clamped) + (1.0 - q_clamped) * math.log2(1.0 - q_clamped)
    )


def shor_preskill_rate(q: float) -> float:
    """Compute asymptotic Shor-Preskill secret key rate r(Q) = max(0, 1 - 2*h(Q))."""
    return max(0.0, 1.0 - 2.0 * binary_entropy(q))


def _theoretical_qber(p_eve: float, p_noise: float) -> float:
    """Expected QBER when Eve induces 0.25*p_eve flip probability followed by independent p_noise."""
    q_eve = 0.25 * p_eve
    return q_eve * (1.0 - p_noise) + (1.0 - q_eve) * p_noise


def _run_trial_batch(
    n_qubits: int,
    trials: int,
    p_eve: float,
    p_noise: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    qbers = np.empty(trials, dtype=np.float64)
    seeds = rng.integers(0, 2**31 - 1, size=trials)
    for i, s in enumerate(seeds):
        res = run_bb84_simulation(
            n_qubits=n_qubits,
            p_eve=p_eve,
            p_noise=p_noise,
            seed=int(s),
            include_trace=False,
        )
        qbers[i] = res["qber"]
    return float(np.mean(qbers)), float(np.std(qbers, ddof=1 if trials > 1 else 0))


def run_monte_carlo_qber_sweep(
    n_qubits: int = 300,
    trials: int = 35,
    seed: int = 101,
) -> dict[str, Any]:
    """Run Monte Carlo BB84 QBER sweeps across pure noise, pure Eve, and offshore noise + Eve."""
    rng = np.random.default_rng(seed)

    noise_grid = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]
    eve_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]

    sweep_a_pure_noise: list[dict[str, Any]] = []
    for pn in noise_grid:
        mean_q, std_q = _run_trial_batch(n_qubits=n_qubits, trials=trials, p_eve=0.0, p_noise=pn, rng=rng)
        sweep_a_pure_noise.append(
            {
                "p_noise": pn,
                "p_eve": 0.0,
                "mean_qber": mean_q,
                "std_qber": std_q,
                "binary_entropy": binary_entropy(mean_q),
                "secret_key_rate": shor_preskill_rate(mean_q),
            }
        )

    sweep_b_pure_eve: list[dict[str, Any]] = []
    for pe in eve_grid:
        mean_q, std_q = _run_trial_batch(n_qubits=n_qubits, trials=trials, p_eve=pe, p_noise=0.0, rng=rng)
        sweep_b_pure_eve.append(
            {
                "p_noise": 0.0,
                "p_eve": pe,
                "mean_qber": mean_q,
                "std_qber": std_q,
                "binary_entropy": binary_entropy(mean_q),
                "secret_key_rate": shor_preskill_rate(mean_q),
            }
        )

    sweep_b_offshore_eve: list[dict[str, Any]] = []
    for pe in eve_grid:
        mean_q, std_q = _run_trial_batch(
            n_qubits=n_qubits,
            trials=trials,
            p_eve=pe,
            p_noise=CALIBRATED_OFFSHORE_NOISE,
            rng=rng,
        )
        sweep_b_offshore_eve.append(
            {
                "p_noise": CALIBRATED_OFFSHORE_NOISE,
                "p_eve": pe,
                "mean_qber": mean_q,
                "std_qber": std_q,
                "binary_entropy": binary_entropy(mean_q),
                "secret_key_rate": shor_preskill_rate(mean_q),
            }
        )

    cal_baseline = sweep_a_pure_noise[1]  # p_noise = 0.02
    cal_mean = cal_baseline["mean_qber"]
    cal_std = max(cal_baseline["std_qber"], 1e-4)

    for row in sweep_b_offshore_eve:
        delta_q = row["mean_qber"] - cal_mean
        z_score = delta_q / cal_std
        row["delta_q_vs_cal"] = delta_q
        row["z_score"] = z_score
        row["attribution"] = (
            "ACTIVE EAVESDROPPING BURST" if z_score >= 3.0 else "STATIONARY FIBER NOISE"
        )

    return {
        "n_qubits": n_qubits,
        "trials": trials,
        "seed": seed,
        "shor_preskill_threshold": SHOR_PRESKILL_THRESHOLD,
        "calibrated_offshore": {
            "p_noise": CALIBRATED_OFFSHORE_NOISE,
            "mean_qber": cal_mean,
            "std_qber": cal_std,
        },
        "sweep_a_pure_noise": sweep_a_pure_noise,
        "sweep_b_pure_eve": sweep_b_pure_eve,
        "sweep_b_offshore_eve": sweep_b_offshore_eve,
    }


def _build_monte_carlo_figure(sweep: dict[str, Any]) -> str:
    """Figure 1: 2D Monte Carlo Error-Bar Plot comparing Pure Noise, Pure Eve, and Offshore + Eve."""
    noise_pts = sweep["sweep_a_pure_noise"]
    eve_pts = sweep["sweep_b_pure_eve"]
    offshore_pts = sweep["sweep_b_offshore_eve"]

    x_noise_pct = [pt["p_noise"] * 100.0 for pt in noise_pts]
    y_noise_pct = [pt["mean_qber"] * 100.0 for pt in noise_pts]
    err_noise_pct = [pt["std_qber"] * 100.0 for pt in noise_pts]

    x_eve_pct = [pt["p_eve"] * 100.0 for pt in eve_pts]
    y_eve_pct = [pt["mean_qber"] * 100.0 for pt in eve_pts]
    err_eve_pct = [pt["std_qber"] * 100.0 for pt in eve_pts]

    y_off_pct = [pt["mean_qber"] * 100.0 for pt in offshore_pts]
    err_off_pct = [pt["std_qber"] * 100.0 for pt in offshore_pts]

    fig = go.Figure()

    # Shaded Shor-Preskill safe (<= 11%) and abort (> 11%) operating bands
    fig.add_hrect(
        y0=0.0,
        y1=11.0,
        fillcolor="rgba(63, 185, 80, 0.08)",
        line_width=0,
        layer="below",
    )
    fig.add_hrect(
        y0=11.0,
        y1=32.0,
        fillcolor="rgba(229, 83, 75, 0.08)",
        line_width=0,
        layer="below",
    )
    fig.add_hline(
        y=11.0,
        line_dash="dash",
        line_color=PALETTE["red"],
        line_width=2,
        annotation_text="Shor-Preskill Abort Cutoff (11.0% QBER)",
        annotation_position="top left",
        annotation_font={"color": PALETTE["red"], "size": 11},
    )

    fig.add_trace(
        go.Scatter(
            name="Sweep B: Pure Eve (p_noise=0%, x=p_eve)",
            x=x_eve_pct,
            y=y_eve_pct,
            error_y={"type": "data", "array": err_eve_pct, "visible": True, "thickness": 1.4},
            mode="lines+markers",
            line={"color": PALETTE["blue"], "width": 2.4},
            marker={"size": 7, "color": PALETTE["blue"]},
            hovertemplate="p_eve=%{x:.0f}%<br>QBER=%{y:.2f}% ± %{error_y.array:.2f}%<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            name="Sweep B+: Offshore Fiber (p_noise=2%) + Eve (x=p_eve)",
            x=x_eve_pct,
            y=y_off_pct,
            error_y={"type": "data", "array": err_off_pct, "visible": True, "thickness": 1.4},
            mode="lines+markers",
            line={"color": PALETTE["red"], "width": 2.4},
            marker={"size": 7, "symbol": "diamond", "color": PALETTE["red"]},
            hovertemplate="p_eve=%{x:.0f}% (p_noise=2%)<br>QBER=%{y:.2f}% ± %{error_y.array:.2f}%<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            name="Sweep A: Pure Channel Noise (p_eve=0%, top x=p_noise)",
            x=x_noise_pct,
            y=y_noise_pct,
            xaxis="x2",
            error_y={"type": "data", "array": err_noise_pct, "visible": True, "thickness": 1.4},
            mode="lines+markers",
            line={"color": PALETTE["amber"], "width": 2.4, "dash": "dot"},
            marker={"size": 7, "symbol": "square", "color": PALETTE["amber"]},
            hovertemplate="p_noise=%{x:.0f}%<br>QBER=%{y:.2f}% ± %{error_y.array:.2f}%<extra></extra>",
        )
    )

    apply_swiss_layout(
        fig,
        title=f"Monte Carlo QBER Envelope (Mean ± 1σ, N={sweep['trials']} Trials × {sweep['n_qubits']} Qubits)",
        height=440,
    )
    fig.update_layout(
        xaxis_title="Eve Intercept-Resend Probability p_eve (%)",
        yaxis_title="Quantum Bit Error Rate — QBER (%)",
        margin={"l": 60, "r": 28, "t": 88, "b": 56},
        yaxis_range=[0, 31],
        xaxis_range=[-3, 104],
        xaxis2={
            "title": {"text": "Pure Channel Noise Probability p_noise (%)", "font": {"color": PALETTE["amber"], "size": 11}},
            "overlaying": "x",
            "side": "top",
            "range": [-0.5, 16.0],
            "showgrid": False,
            "tickfont": {"color": PALETTE["amber"], "size": 10},
            "linecolor": PALETTE["border"],
        },
        legend={
            "orientation": "h",
            "y": -0.22,
            "x": 0.0,
            "bgcolor": "rgba(21,25,31,0.9)",
            "bordercolor": PALETTE["border"],
            "borderwidth": 1,
        },
    )
    return render_plotly(fig, div_id="mod02-fig-monte-carlo")


def _build_shor_preskill_figure(sweep: dict[str, Any]) -> str:
    """Figure 2: Shor-Preskill Secret Key Rate r(Q) curve collapsing to 0 at 11.0%."""
    q_vals = np.linspace(0.0, 0.16, 161)
    r_vals = [shor_preskill_rate(float(q)) for q in q_vals]
    h_vals = [binary_entropy(float(q)) for q in q_vals]

    cal = sweep["calibrated_offshore"]
    cal_q = cal["mean_qber"]
    cal_r = shor_preskill_rate(cal_q)

    fig = go.Figure()
    fig.add_vrect(
        x0=0.0,
        x1=11.0,
        fillcolor="rgba(63, 185, 80, 0.07)",
        line_width=0,
        layer="below",
    )
    fig.add_vrect(
        x0=11.0,
        x1=16.0,
        fillcolor="rgba(229, 83, 75, 0.08)",
        line_width=0,
        layer="below",
    )
    fig.add_vline(
        x=11.0,
        line_dash="dash",
        line_color=PALETTE["red"],
        line_width=2,
        annotation_text="11.0% Key Collapse",
        annotation_position="top right",
        annotation_font={"color": PALETTE["red"], "size": 11},
    )

    fig.add_trace(
        go.Scatter(
            name="Secret Key Rate r(Q) = max(0, 1 − 2·h(Q))",
            x=q_vals * 100.0,
            y=r_vals,
            mode="lines",
            line={"color": PALETTE["green"], "width": 3},
            fill="tozeroy",
            fillcolor="rgba(63, 185, 80, 0.14)",
            hovertemplate="QBER=%{x:.2f}%<br>r(Q)=%{y:.3f} bits/sifted-bit<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            name="Binary Entropy h(Q)",
            x=q_vals * 100.0,
            y=h_vals,
            mode="lines",
            line={"color": PALETTE["muted"], "width": 1.8, "dash": "dot"},
            hovertemplate="QBER=%{x:.2f}%<br>h(Q)=%{y:.3f}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            name=f"Calibrated Offshore Baseline ({cal_q*100:.2f}% QBER)",
            x=[cal_q * 100.0],
            y=[cal_r],
            mode="markers",
            marker={"size": 10, "color": PALETTE["amber"], "line": {"color": PALETTE["bg"], "width": 1.5}},
            hovertemplate="Offshore Baseline<br>QBER=%{x:.2f}%<br>r(Q)=%{y:.3f}<extra></extra>",
        )
    )

    apply_swiss_layout(
        fig,
        title="Shor-Preskill Secret Key Distillation Rate r(Q) vs Quantum Bit Error Rate",
        height=380,
    )
    fig.update_layout(
        xaxis_title="Observed QBER (%)",
        yaxis_title="Rate / Entropy (bits per sifted bit)",
        xaxis_range=[0, 16],
        yaxis_range=[0, 1.05],
        legend={
            "orientation": "h",
            "y": -0.22,
            "x": 0.0,
            "bgcolor": "rgba(21,25,31,0.9)",
            "bordercolor": PALETTE["border"],
            "borderwidth": 1,
        },
    )
    return render_plotly(fig, div_id="mod02-fig-shor-preskill")


def _build_surface_3d_figure() -> str:
    """Figure 3: Rotatable 3D Plotly go.Surface of Q(p_eve, p_noise) intersected by 11% Abort Plane."""
    p_eve_axis = np.linspace(0.0, 1.0, 26)
    p_noise_axis = np.linspace(0.0, 0.15, 22)
    eve_grid, noise_grid = np.meshgrid(p_eve_axis, p_noise_axis)

    q_surface_pct = (
        (0.25 * eve_grid) * (1.0 - noise_grid) + (1.0 - 0.25 * eve_grid) * noise_grid
    ) * 100.0
    abort_plane_pct = np.full_like(q_surface_pct, 11.0)

    fig = go.Figure(
        data=[
            go.Surface(
                name="Q(p_eve, p_noise)",
                x=p_eve_axis * 100.0,
                y=p_noise_axis * 100.0,
                z=q_surface_pct,
                colorscale=[
                    [0.0, PALETTE["green"]],
                    [0.32, PALETTE["amber"]],
                    [0.65, PALETTE["red"]],
                    [1.0, "#B8332E"],
                ],
                cmin=0.0,
                cmax=36.0,
                colorbar={
                    "title": {"text": "QBER (%)", "font": {"color": PALETTE["text"], "size": 11}},
                    "tickfont": {"color": PALETTE["muted"], "size": 10},
                    "thickness": 14,
                },
                hovertemplate=(
                    "p_eve: %{x:.1f}%<br>p_noise: %{y:.1f}%<br>Expected QBER: %{z:.2f}%<extra></extra>"
                ),
            ),
            go.Surface(
                name="11% Abort Plane",
                x=p_eve_axis * 100.0,
                y=p_noise_axis * 100.0,
                z=abort_plane_pct,
                colorscale=[[0.0, PALETTE["red"]], [1.0, PALETTE["red"]]],
                opacity=0.42,
                showscale=False,
                hovertemplate="Shor-Preskill Threshold: 11.0%<extra></extra>",
            ),
        ]
    )

    apply_swiss_layout(
        fig,
        title="3D Operating Surface Q(p_eve, p_noise) Intersected by 11.0% Shor-Preskill Abort Plane",
        height=460,
    )
    fig.update_layout(
        margin={"l": 18, "r": 18, "t": 56, "b": 20},
        scene={
            "bgcolor": PALETTE["bg"],
            "xaxis": {
                "title": {"text": "p_eve (%)"},
                "gridcolor": PALETTE["grid"],
                "backgroundcolor": PALETTE["bg"],
                "color": PALETTE["muted"],
            },
            "yaxis": {
                "title": {"text": "p_noise (%)"},
                "gridcolor": PALETTE["grid"],
                "backgroundcolor": PALETTE["bg"],
                "color": PALETTE["muted"],
            },
            "zaxis": {
                "title": {"text": "QBER (%)"},
                "range": [0, 38],
                "gridcolor": PALETTE["grid"],
                "backgroundcolor": PALETTE["bg"],
                "color": PALETTE["muted"],
            },
            "camera": {"eye": {"x": 1.45, "y": -1.55, "z": 0.95}},
        },
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.02,
                "y": 0.98,
                "bgcolor": PALETTE["surface_alt"],
                "bordercolor": PALETTE["border"],
                "font": {"color": PALETTE["text"], "size": 11},
                "buttons": [
                    {
                        "label": "Reset Camera",
                        "method": "relayout",
                        "args": [{"scene.camera.eye": {"x": 1.45, "y": -1.55, "z": 0.95}}],
                    }
                ],
            }
        ],
    )
    return render_plotly(fig, div_id="mod02-fig-surface-3d")


def _build_interactive_html() -> str:
    """Interactive Monte Carlo QBER & Anomaly Attribution Lab with mod02- prefix and IIFE JS."""
    return """
<style>
  .mod02-lab {
    background: #0E1013;
    border: 1px solid #262D38;
    padding: 16px;
    color: #EAECEF;
    font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif;
  }
  .mod02-controls {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
    padding-bottom: 14px;
    border-bottom: 1px solid #262D38;
    margin-bottom: 14px;
  }
  .mod02-control-box {
    background: #15191F;
    border: 1px solid #262D38;
    padding: 10px 12px;
  }
  .mod02-control-head {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-family: 'JetBrains Mono', Consolas, monospace;
    color: #9AA4B2;
    margin-bottom: 8px;
  }
  .mod02-control-val {
    color: #EAECEF;
    font-weight: 600;
  }
  .mod02-slider {
    width: 100%;
    accent-color: #5BA4F5;
    cursor: pointer;
  }
  .mod02-select {
    width: 100%;
    background: #0E1013;
    color: #EAECEF;
    border: 1px solid #262D38;
    padding: 6px 8px;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 12px;
  }
  .mod02-readout-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }
  .mod02-card {
    background: #15191F;
    border: 1px solid #262D38;
    padding: 10px 12px;
  }
  .mod02-card-title {
    font-size: 11px;
    color: #9AA4B2;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-family: 'JetBrains Mono', Consolas, monospace;
  }
  .mod02-card-val {
    margin-top: 4px;
    font-size: 17px;
    font-weight: 600;
    font-family: 'JetBrains Mono', Consolas, monospace;
  }
  .mod02-badge-safe {
    display: inline-block;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 600;
    font-family: 'JetBrains Mono', Consolas, monospace;
    background: rgba(63, 185, 80, 0.14);
    color: #3FB950;
    border: 1px solid #3FB950;
  }
  .mod02-badge-warn {
    display: inline-block;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 600;
    font-family: 'JetBrains Mono', Consolas, monospace;
    background: rgba(224, 168, 59, 0.14);
    color: #E0A83B;
    border: 1px solid #E0A83B;
  }
  .mod02-badge-danger {
    display: inline-block;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 600;
    font-family: 'JetBrains Mono', Consolas, monospace;
    background: rgba(229, 83, 75, 0.14);
    color: #E5534B;
    border: 1px solid #E5534B;
  }
  .mod02-ci-panel {
    background: #15191F;
    border: 1px solid #262D38;
    padding: 12px 14px;
  }
  .mod02-ci-header {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-family: 'JetBrains Mono', Consolas, monospace;
    color: #9AA4B2;
    margin-bottom: 8px;
  }
  .mod02-ci-track {
    position: relative;
    height: 22px;
    background: #0E1013;
    border: 1px solid #262D38;
    overflow: hidden;
  }
  .mod02-ci-band {
    position: absolute;
    top: 3px;
    bottom: 3px;
    background: rgba(91, 164, 245, 0.38);
    border: 1px solid #5BA4F5;
  }
  .mod02-ci-mean {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 3px;
    background: #EAECEF;
  }
  .mod02-ci-cutoff {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: #E5534B;
  }
</style>

<div id="mod02-root" class="mod02-lab">
  <div class="mod02-controls">
    <div class="mod02-control-box">
      <div class="mod02-control-head">
        <span>Channel Noise (p_noise)</span>
        <span id="mod02-noise-val" class="mod02-control-val">2.0%</span>
      </div>
      <input id="mod02-noise-slider" class="mod02-slider" type="range" min="0" max="15" step="0.5" value="2" />
    </div>
    <div class="mod02-control-box">
      <div class="mod02-control-head">
        <span>Eve Intercept Rate (p_eve)</span>
        <span id="mod02-eve-val" class="mod02-control-val">0%</span>
      </div>
      <input id="mod02-eve-slider" class="mod02-slider" type="range" min="0" max="100" step="5" value="0" />
    </div>
    <div class="mod02-control-box">
      <div class="mod02-control-head">
        <span>Monte Carlo Trials</span>
        <span id="mod02-trials-val" class="mod02-control-val">35</span>
      </div>
      <select id="mod02-trials-select" class="mod02-select">
        <option value="30">30 Trials (300 qubits/trial)</option>
        <option value="50" selected>50 Trials (300 qubits/trial)</option>
        <option value="100">100 Trials (300 qubits/trial)</option>
      </select>
    </div>
  </div>

  <div class="mod02-readout-grid">
    <div class="mod02-card">
      <div class="mod02-card-title">Noise Contribution</div>
      <div id="mod02-out-noise" class="mod02-card-val">2.00%</div>
    </div>
    <div class="mod02-card">
      <div class="mod02-card-title">Eve Contribution</div>
      <div id="mod02-out-eve" class="mod02-card-val">0.00%</div>
    </div>
    <div class="mod02-card">
      <div class="mod02-card-title">Monte Carlo QBER (Mean ± σ)</div>
      <div id="mod02-out-qber" class="mod02-card-val">2.00% ± 0.81%</div>
    </div>
    <div class="mod02-card">
      <div class="mod02-card-title">Binary Entropy h(Q)</div>
      <div id="mod02-out-hq" class="mod02-card-val">0.141</div>
    </div>
    <div class="mod02-card">
      <div class="mod02-card-title">Secret Key Rate (@ 1 MHz)</div>
      <div id="mod02-out-rate" class="mod02-card-val">358.6 kbps</div>
    </div>
    <div class="mod02-card">
      <div class="mod02-card-title">Anomaly Attribution</div>
      <div id="mod02-out-attr-wrap" class="mod02-card-val">
        <span id="mod02-out-attr" class="mod02-badge-safe">STATIONARY NOISE (Z=0.0)</span>
      </div>
    </div>
  </div>

  <div class="mod02-ci-panel">
    <div class="mod02-ci-header">
      <span>Live QBER ± 1σ Confidence Interval vs 11.0% Shor-Preskill Cutoff (Scale: 0–32%)</span>
      <span id="mod02-ci-verdict">SAFE OPERATING MARGIN</span>
    </div>
    <div class="mod02-ci-track">
      <div id="mod02-ci-band" class="mod02-ci-band" style="left: 3.7%; width: 5.0%;"></div>
      <div id="mod02-ci-mean" class="mod02-ci-mean" style="left: 6.25%;"></div>
      <div id="mod02-ci-cutoff" class="mod02-ci-cutoff" style="left: 34.375%;"></div>
    </div>
  </div>
</div>

<script>
(function() {
  const noiseSlider = document.getElementById("mod02-noise-slider");
  const eveSlider = document.getElementById("mod02-eve-slider");
  const trialsSelect = document.getElementById("mod02-trials-select");

  const noiseValEl = document.getElementById("mod02-noise-val");
  const eveValEl = document.getElementById("mod02-eve-val");
  const trialsValEl = document.getElementById("mod02-trials-val");

  const outNoise = document.getElementById("mod02-out-noise");
  const outEve = document.getElementById("mod02-out-eve");
  const outQber = document.getElementById("mod02-out-qber");
  const outHq = document.getElementById("mod02-out-hq");
  const outRate = document.getElementById("mod02-out-rate");
  const outAttr = document.getElementById("mod02-out-attr");
  const ciVerdict = document.getElementById("mod02-ci-verdict");
  const ciBand = document.getElementById("mod02-ci-band");
  const ciMean = document.getElementById("mod02-ci-mean");

  function hBinary(q) {
    if (q <= 0 || q >= 1) return 0;
    return -(q * Math.log2(q) + (1 - q) * Math.log2(1 - q));
  }

  function simulateMonteCarlo(pNoise, pEve, trials) {
    const qExpected = (0.25 * pEve) * (1 - pNoise) + (1 - 0.25 * pEve) * pNoise;
    const siftedN = 150; // expected sifted bits from 300 raw qubits
    let seed = Math.round(pNoise * 10000) * 31 + Math.round(pEve * 1000) * 17 + trials;
    function nextRand() {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    }

    const samples = [];
    for (let t = 0; t < trials; t++) {
      let errs = 0;
      for (let i = 0; i < siftedN; i++) {
        if (nextRand() < qExpected) errs++;
      }
      samples.push(errs / siftedN);
    }
    const mean = samples.reduce((a, b) => a + b, 0) / trials;
    const variance = samples.reduce((acc, x) => acc + (x - mean) * (x - mean), 0) / Math.max(1, trials - 1);
    return { mean: mean, std: Math.sqrt(variance) };
  }

  function update() {
    const pNoise = parseFloat(noiseSlider.value) / 100.0;
    const pEve = parseFloat(eveSlider.value) / 100.0;
    const trials = parseInt(trialsSelect.value, 10) || 50;

    noiseValEl.textContent = (pNoise * 100).toFixed(1) + "%";
    eveValEl.textContent = (pEve * 100).toFixed(0) + "%";
    trialsValEl.textContent = String(trials);

    const mc = simulateMonteCarlo(pNoise, pEve, trials);
    const eveContrib = 0.25 * pEve;
    const noiseContrib = pNoise * (1 - eveContrib);
    const hq = hBinary(mc.mean);
    const r = Math.max(0.0, 1.0 - 2.0 * hq);
    // 1 MHz clock -> 0.5 MHz sifted rate -> 500 kbps * r(Q)
    const kbps = 500.0 * r;

    // Stationary offshore reference: Q_cal = 2.0%, sigma_cal = 0.8%
    const zScore = (mc.mean - 0.02) / 0.008;

    outNoise.textContent = (noiseContrib * 100).toFixed(2) + "%";
    outEve.textContent = (eveContrib * 100).toFixed(2) + "%";
    outQber.textContent = (mc.mean * 100).toFixed(2) + "% ± " + (mc.std * 100).toFixed(2) + "%";
    outHq.textContent = hq.toFixed(3);
    outRate.textContent = kbps.toFixed(1) + " kbps";

    if (pEve > 0.05 && zScore >= 3.0) {
      outAttr.className = "mod02-badge-danger";
      outAttr.textContent = "EVE BURST (Z=" + zScore.toFixed(1) + ")";
    } else if (mc.mean > 0.11) {
      outAttr.className = "mod02-badge-danger";
      outAttr.textContent = "EXCESS NOISE ABORT (Z=" + zScore.toFixed(1) + ")";
    } else if (zScore >= 2.5) {
      outAttr.className = "mod02-badge-warn";
      outAttr.textContent = "ELEVATED DRIFT (Z=" + zScore.toFixed(1) + ")";
    } else {
      outAttr.className = "mod02-badge-safe";
      outAttr.textContent = "STATIONARY FIBER (Z=" + zScore.toFixed(1) + ")";
    }

    const scaleMax = 32.0;
    const meanPct = Math.min(scaleMax, Math.max(0, mc.mean * 100.0));
    const lowPct = Math.max(0, (mc.mean - mc.std) * 100.0);
    const highPct = Math.min(scaleMax, (mc.mean + mc.std) * 100.0);

    ciMean.style.left = ((meanPct / scaleMax) * 100).toFixed(2) + "%";
    ciBand.style.left = ((lowPct / scaleMax) * 100).toFixed(2) + "%";
    ciBand.style.width = (((highPct - lowPct) / scaleMax) * 100).toFixed(2) + "%";

    if (mc.mean > 0.11) {
      ciBand.style.background = "rgba(229, 83, 75, 0.38)";
      ciBand.style.borderColor = "#E5534B";
      ciVerdict.textContent = "ABORT: QBER EXCEEDS 11.0% CUTOFF";
      ciVerdict.style.color = "#E5534B";
    } else {
      ciBand.style.background = "rgba(63, 185, 80, 0.35)";
      ciBand.style.borderColor = "#3FB950";
      ciVerdict.textContent = "SAFE OPERATING MARGIN (" + (11.0 - mc.mean * 100).toFixed(2) + "% headroom)";
      ciVerdict.style.color = "#3FB950";
    }
  }

  noiseSlider.addEventListener("input", update);
  eveSlider.addEventListener("input", update);
  trialsSelect.addEventListener("change", update);
  update();
})();
</script>
"""


def render_module() -> dict[str, Any]:
    """Render Module 02 (Eavesdropping Signature & Shor-Preskill QBER Analysis)."""
    sweep = run_monte_carlo_qber_sweep(n_qubits=300, trials=35, seed=101)
    cal_mean = sweep["calibrated_offshore"]["mean_qber"]
    cal_std = sweep["calibrated_offshore"]["std_qber"]

    # Build concise regime table distinguishing stationary calibrated noise vs Eve bursts
    pure_0 = sweep["sweep_a_pure_noise"][0]
    offshore_cal = sweep["sweep_a_pure_noise"][1]
    offshore_high_noise = sweep["sweep_a_pure_noise"][4]  # p_noise = 0.08
    offshore_eve_40 = sweep["sweep_b_offshore_eve"][4]  # p_eve = 0.4, p_noise = 0.02
    full_eve = sweep["sweep_b_pure_eve"][-1]  # p_eve = 1.0, p_noise = 0.0

    selected_regimes = [
        ("Ideal Quantum Fiber (p_noise=0%, p_eve=0%)", pure_0, 0.0, "NOMINAL (PASS)"),
        ("Calibrated Offshore Fiber (p_noise=2%, p_eve=0%)", offshore_cal, 0.0, "SAFE — STATIONARY NOISE"),
        (
            "Degraded Splice Noise (p_noise=8%, p_eve=0%)",
            offshore_high_noise,
            (offshore_high_noise["mean_qber"] - cal_mean) / cal_std,
            "WARN — HIGH ATTENUATION",
        ),
        (
            "Offshore + Partial Eve (p_noise=2%, p_eve=40%)",
            offshore_eve_40,
            offshore_eve_40["z_score"],
            "ABORT — EVE BURST",
        ),
        (
            "Full Eve Intercept-Resend (p_noise=0%, p_eve=100%)",
            full_eve,
            (full_eve["mean_qber"] - cal_mean) / cal_std,
            "ABORT — EVE BURST",
        ),
    ]

    metrics_table = [
        {
            "metric": name,
            "baseline": f"Z = {z_val:+.1f}σ vs Offshore Cal",
            "observed": f"QBER {row['mean_qber']*100:.2f}% ± {row['std_qber']*100:.2f}%",
            "threshold_or_target": f"<= 11.0% | r(Q)={row['secret_key_rate']:.3f}",
            "verdict": verdict,
        }
        for name, row, z_val, verdict in selected_regimes
    ]

    fig1_html = _build_monte_carlo_figure(sweep)
    fig2_html = _build_shor_preskill_figure(sweep)
    fig3_html = _build_surface_3d_figure()

    data: dict[str, Any] = {
        "id": "02",
        "slug": "02_Eavesdropping_and_QBER",
        "title": "Module 02 — Eavesdropping Detection, Shor-Preskill Bound & Monte Carlo QBER",
        "objective": (
            "Quantify Monte Carlo QBER statistics across channel bit-flip noise and Eve intercept-resend rates, "
            "derive the Shor-Preskill secret key rate r(Q), and separate stationary offshore fiber noise from active eavesdropping bursts."
        ),
        "prerequisites": [
            "BB84 sifting and QBER definition from Module 01",
            "Binary Shannon entropy h(Q) = -Q log₂ Q - (1 - Q) log₂(1 - Q)",
            "Standard score (Z-score) anomaly detection over rolling telemetry windows",
        ],
        "learning_outcome": (
            "Engineers and GET trainees can calculate secret key distillation rate r(Q), explain why key rate "
            "collapses to zero at 11.0% QBER, and separate environmental splice drift from active fiber tapping."
        ),
        "simulator_disclosure": {
            "mode_label": "Qiskit Statevector Monte Carlo Sweep (35 Trials) + Inline JS Analyzer — Not Physical Photon Hardware",
            "simulator": "qiskit.quantum_info.Statevector via mod01_bb84.run_bb84_simulation",
            "qiskit_version": qiskit.__version__,
            "numpy_version": np.__version__,
        },
        "assumptions": [
            "Shor-Preskill asymptotic one-way post-processing rate r(Q) = max(0, 1 - 2·h(Q)) without finite-key penalty.",
            "Independent bit-flip channel noise p_noise applied after Eve's intercept-resend interaction.",
            "300 raw qubits per Monte Carlo trial (~150 sifted bits) yielding binomial sampling σ ≈ sqrt(Q(1-Q)/N_sifted).",
        ],
        "figures_html": [
            {
                "title": "1. Monte Carlo QBER Envelope (Mean ± 1σ, N=35 Trials × 300 Qubits)",
                "caption": (
                    "Compares Sweep A (Pure Channel Noise, amber), Sweep B (Pure Eve, blue), and combined "
                    "Offshore Noise (2%) + Eve (red) against the 11.0% Shor-Preskill abort boundary."
                ),
                "html": fig1_html,
            },
            {
                "title": "2. Shor-Preskill Secret Key Distillation Rate r(Q) vs Quantum Bit Error Rate",
                "caption": (
                    f"Calibrated offshore fiber ({cal_mean*100:.2f}% QBER) retains r(Q) = {offshore_cal['secret_key_rate']:.3f} "
                    "bits per sifted bit; above 11.0% QBER, r(Q) collapses to 0.000."
                ),
                "html": fig2_html,
            },
            {
                "title": "3. 3D Operating Surface Q(p_eve, p_noise) Intersected by 11.0% Shor-Preskill Abort Plane",
                "caption": (
                    "Rotatable surface illustrating the joint parameter boundary where combined fiber noise and "
                    "eavesdropping cross the 11.0% key-distillation cutoff."
                ),
                "html": fig3_html,
            },
        ],
        "interactive_html": _build_interactive_html(),
        "metrics_table": metrics_table,
        "observation_questions": [
            {
                "q": "Why does the Shor-Preskill secret key rate r(Q) = 1 - 2·h(Q) reach zero near 11.0% QBER?",
                "a": "At Q ≈ 0.110, binary entropy h(Q) ≈ 0.500, so error-correction leakage plus privacy-amplification compression consumes 100% of the sifted key.",
            },
            {
                "q": "How does TwinGuard distinguish calibrated offshore fiber noise (~2% QBER) from an active Eve tap?",
                "a": "Stationary subsea fiber noise stays near 2.0% ± 0.8% (|Z| < 2.5), whereas an active tap injects ΔQ ≈ +0.25·p_eve and triggers a sharp Z-score spike (Z > 3.0) across consecutive windows.",
            },
            {
                "q": "What happens when 2% offshore fiber noise combines with a 40% partial intercept-resend attack?",
                "a": "Expected QBER rises to ~11.8%, crossing the 11.0% abort boundary even though neither source alone looks extreme at first glance.",
            },
        ],
        "interpretation_guide": (
            "In Figure 1, curves inside the green shaded band (QBER <= 11%) support positive key distillation; entering "
            "the red band forces immediate abort. Figure 2 shows exact key-rate collapse at 11.0%, and Figure 3 maps the "
            "joint (p_eve, p_noise) safety manifold."
        ),
        "limitations": [
            "Asymptotic Shor-Preskill bound does not include finite-size statistical confidence penalties.",
            "Symmetric bit-flip noise model omits bursty polarization-mode dispersion spikes.",
            "Assumes independent identically distributed photon errors within each 300-qubit window.",
        ],
        "conclusion": (
            f"Calibrated offshore fiber ({cal_mean*100:.2f}% ± {cal_std*100:.2f}% QBER) operates safely with "
            f"r(Q) = {offshore_cal['secret_key_rate']:.3f}, while active intercept-resend attacks trigger immediate "
            "Z-score attribution and Shor-Preskill session abort above 11.0% QBER."
        ),
    }
    return validate_module_dict(data)


if __name__ == "__main__":
    t0 = time.perf_counter()
    module_dict = render_module()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out = write_self_preview(module_dict, "preview_mod02.html")
    print(f"[mod02] Validated mod02_qber_eve in {elapsed_ms} ms -> {out}")
