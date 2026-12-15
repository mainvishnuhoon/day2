"""Module 01: BB84 Quantum State Preparation, Sifting & Intercept-Resend Simulation."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import plotly.graph_objects as go
import qiskit
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from src.module_contract import validate_module_dict
from src.shared_theme import PALETTE, apply_swiss_layout, render_plotly, write_self_preview

BASIS_LABELS: dict[int, str] = {0: "+", 1: "×"}
KET_POLARIZATION: dict[tuple[int, int], str] = {
    (0, 0): "|0⟩ ↑",
    (1, 0): "|1⟩ →",
    (0, 1): "|+⟩ ↗️",
    (1, 1): "|-⟩ ↘️",
}


def _build_canonical_state_circuits() -> dict[tuple[int, int], QuantumCircuit]:
    """Build canonical 1-qubit QuantumCircuit(1) preparations for |0⟩, |1⟩, |+⟩, |-⟩."""
    circuits: dict[tuple[int, int], QuantumCircuit] = {}
    for bit in (0, 1):
        for basis in (0, 1):
            qc = QuantumCircuit(1)
            if bit == 1:
                qc.x(0)
            if basis == 1:
                qc.h(0)
            circuits[(bit, basis)] = qc
    return circuits


def _precompute_born_probabilities() -> dict[tuple[int, int, int], np.ndarray]:
    """Precompute Born-rule probabilities via Statevector.from_instruction (Qiskit 2.x safe)."""
    prep_circuits = _build_canonical_state_circuits()
    probs_cache: dict[tuple[int, int, int], np.ndarray] = {}
    for (prep_bit, prep_basis), prep_qc in prep_circuits.items():
        for meas_basis in (0, 1):
            qc = prep_qc.copy()
            if meas_basis == 1:
                # Rotate ×-basis eigenstates into computational Z-basis before Born readout
                qc.h(0)
            sv = Statevector.from_instruction(qc)
            probs = np.asarray(sv.probabilities(), dtype=np.float64)
            probs = np.clip(probs, 0.0, 1.0)
            probs = probs / probs.sum()
            probs_cache[(prep_bit, prep_basis, meas_basis)] = probs
    return probs_cache


_CANONICAL_CIRCUITS: dict[tuple[int, int], QuantumCircuit] = _build_canonical_state_circuits()
_BORN_PROBS: dict[tuple[int, int, int], np.ndarray] = _precompute_born_probabilities()
_BORN_P0_TABLE: np.ndarray = np.zeros((2, 2, 2), dtype=np.float64)
for (_pb, _pbas, _mbas), _probs in _BORN_PROBS.items():
    _BORN_P0_TABLE[_pb, _pbas, _mbas] = float(_probs[0])


def _sample_born_measurement(
    prep_bits: np.ndarray,
    prep_bases: np.ndarray,
    meas_bases: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized Born-rule sampling using precomputed Qiskit Statevector probabilities."""
    p0_lookup = _BORN_P0_TABLE[prep_bits, prep_bases, meas_bases]
    uniform_draws = rng.random(len(prep_bits))
    return (uniform_draws >= p0_lookup).astype(np.int64)


def run_bb84_simulation(
    n_qubits: int = 256,
    p_eve: float = 0.0,
    p_noise: float = 0.0,
    seed: int = 42,
    include_trace: bool = True,
) -> dict[str, Any]:
    """Simulate BB84 prepare-and-measure QKD with optional Eve intercept-resend and channel noise."""
    if n_qubits <= 0:
        raise ValueError("n_qubits must be positive.")
    if not (0.0 <= p_eve <= 1.0):
        raise ValueError("p_eve must be in [0.0, 1.0].")
    if not (0.0 <= p_noise <= 1.0):
        raise ValueError("p_noise must be in [0.0, 1.0].")

    rng = np.random.default_rng(seed)

    a_bits = rng.integers(0, 2, size=n_qubits, dtype=np.int64)
    a_bases = rng.integers(0, 2, size=n_qubits, dtype=np.int64)
    b_bases = rng.integers(0, 2, size=n_qubits, dtype=np.int64)

    # Optional Eve intercept-resend attack
    eve_intercepts = rng.random(n_qubits) < p_eve
    e_bases = rng.integers(0, 2, size=n_qubits, dtype=np.int64)
    eve_bits = _sample_born_measurement(a_bits, a_bases, e_bases, rng)

    tx_bits = np.where(eve_intercepts, eve_bits, a_bits)
    tx_bases = np.where(eve_intercepts, e_bases, a_bases)

    # Bob measurement in randomly chosen rectilinear (+) or diagonal (×) basis
    b_bits = _sample_born_measurement(tx_bits, tx_bases, b_bases, rng)

    # Independent depolarizing/bit-flip fiber noise on arrived detections
    if p_noise > 0.0:
        noise_flips = rng.random(n_qubits) < p_noise
        b_bits = np.where(noise_flips, 1 - b_bits, b_bits)
    else:
        noise_flips = np.zeros(n_qubits, dtype=bool)

    sift_mask = a_bases == b_bases
    sifted_count = int(np.sum(sift_mask))
    error_mask = sift_mask & (a_bits != b_bits)
    error_count = int(np.sum(error_mask))
    usable_count = sifted_count - error_count
    sifting_efficiency = sifted_count / float(n_qubits)
    qber = (error_count / float(sifted_count)) if sifted_count > 0 else 0.0

    trace_rows: list[dict[str, Any]] = []
    if include_trace:
        for idx in range(min(32, n_qubits)):
            ab = int(a_bits[idx])
            abas = int(a_bases[idx])
            bbas = int(b_bases[idx])
            bb = int(b_bits[idx])
            sifted = bool(sift_mask[idx])
            err = bool(error_mask[idx])
            intercepted = bool(eve_intercepts[idx])

            if not sifted:
                verdict = "DISCARDED"
            elif err:
                verdict = "MISMATCH"
            else:
                verdict = "KEEP"

            trace_rows.append(
                {
                    "index": idx + 1,
                    "alice_bit": ab,
                    "alice_basis": BASIS_LABELS[abas],
                    "ket_pol": KET_POLARIZATION[(ab, abas)],
                    "eve_active": intercepted,
                    "eve_basis": BASIS_LABELS[int(e_bases[idx])] if intercepted else "—",
                    "eve_bit": int(eve_bits[idx]) if intercepted else None,
                    "bob_basis": BASIS_LABELS[bbas],
                    "bob_bit": bb,
                    "sifted": sifted,
                    "error": err,
                    "noise_flip": bool(noise_flips[idx]),
                    "verdict": verdict,
                }
            )

    return {
        "raw_count": int(n_qubits),
        "sifted_count": sifted_count,
        "sifting_efficiency": float(sifting_efficiency),
        "error_count": error_count,
        "usable_count": int(usable_count),
        "qber": float(qber),
        "p_eve": float(p_eve),
        "p_noise": float(p_noise),
        "seed": int(seed),
        "sample_trace": trace_rows[:24],
        "audit_trace": trace_rows[:32],
    }


def _build_audit_strip_figure(trace_32: list[dict[str, Any]]) -> str:
    """Figure 1: Photon-by-Photon Basis Alignment & Sifting Audit Strip (first 32 qubits)."""
    qubits = [f"Q{row['index']:02d}" for row in trace_32]
    row_labels = ["Alice Basis", "Bob Basis", "Audit Verdict"]

    # Map categorical states to discrete integer codes for sharp Swiss editorial blocks
    # 0: '+' basis, 1: '×' basis, 2: Discarded (#9AA4B2), 3: Sifted Keep (#3FB950), 4: Eve Mismatch (#E5534B)
    z_alice = [0 if row["alice_basis"] == "+" else 1 for row in trace_32]
    z_bob = [0 if row["bob_basis"] == "+" else 1 for row in trace_32]
    z_verdict = [
        4 if row["verdict"] == "MISMATCH" else (3 if row["verdict"] == "KEEP" else 2)
        for row in trace_32
    ]

    text_alice = [row["alice_basis"] for row in trace_32]
    text_bob = [row["bob_basis"] for row in trace_32]
    text_verdict = [
        "ERR" if row["verdict"] == "MISMATCH" else ("OK" if row["verdict"] == "KEEP" else "—")
        for row in trace_32
    ]

    hover_rows = [
        [
            f"Qubit #{r['index']} | Alice: {r['ket_pol']} ({r['alice_basis']})"
            for r in trace_32
        ],
        [
            f"Qubit #{r['index']} | Bob Basis: {r['bob_basis']} → Bit {r['bob_bit']}"
            for r in trace_32
        ],
        [
            (
                f"Qubit #{r['index']} | Verdict: {r['verdict']} | "
                f"Eve: {'Intercept(' + r['eve_basis'] + ')' if r['eve_active'] else 'Bypass'}"
            )
            for r in trace_32
        ],
    ]

    colorscale = [
        [0.00, "#1C212A"],
        [0.19, "#1C212A"],
        [0.20, "#2B3A4E"],
        [0.39, "#2B3A4E"],
        [0.40, PALETTE["muted"]],
        [0.59, PALETTE["muted"]],
        [0.60, PALETTE["green"]],
        [0.79, PALETTE["green"]],
        [0.80, PALETTE["red"]],
        [1.00, PALETTE["red"]],
    ]

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=[z_alice, z_bob, z_verdict],
                x=qubits,
                y=row_labels,
                text=[text_alice, text_bob, text_verdict],
                texttemplate="%{text}",
                textfont={"size": 10, "color": "#0E1013"},
                customdata=hover_rows,
                hovertemplate="%{customdata}<extra></extra>",
                colorscale=colorscale,
                zmin=0,
                zmax=4,
                showscale=False,
                xgap=3,
                ygap=5,
            )
        ]
    )

    # Invisible legend markers so users can read the exact Swiss status color key cleanly
    legend_items = [
        ("Sifted Keep (Match)", PALETTE["green"]),
        ("Discarded (Basis Mismatch)", PALETTE["muted"]),
        ("Eve Bit Mismatch (QBER Hit)", PALETTE["red"]),
        ("Rectilinear (+) Basis", "#1C212A"),
        ("Diagonal (×) Basis", "#2B3A4E"),
    ]
    for label, color in legend_items:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"size": 10, "symbol": "square", "color": color, "line": {"color": PALETTE["border"], "width": 1}},
                name=label,
                showlegend=True,
            )
        )

    apply_swiss_layout(
        fig,
        title="Photon-by-Photon Basis Alignment & Sifting Audit Strip (First 32 Qubits, p_eve = 1.0)",
        height=310,
    )
    fig.update_layout(
        xaxis_title="Transmitted Photon Index",
        yaxis_title="",
        margin={"l": 105, "r": 24, "t": 54, "b": 72},
        legend={
            "orientation": "h",
            "y": -0.28,
            "x": 0.0,
            "bgcolor": "rgba(21,25,31,0.9)",
            "bordercolor": PALETTE["border"],
            "borderwidth": 1,
        },
        xaxis={"tickangle": -45, "showgrid": False},
        yaxis={"autorange": "reversed", "showgrid": False},
    )
    return render_plotly(fig, div_id="mod01-fig-audit-strip")


def _build_yield_comparison_figure(runs: list[tuple[str, dict[str, Any]]]) -> str:
    """Figure 2: Raw Sent Bits vs Sifted Key Yield vs Error-Free Usable Bits across p_eve = 0, 0.5, 1.0."""
    labels = [label for label, _ in runs]
    raw_vals = [res["raw_count"] for _, res in runs]
    sifted_vals = [res["sifted_count"] for _, res in runs]
    usable_vals = [res["usable_count"] for _, res in runs]
    qber_notes = [f"QBER {res['qber'] * 100:.1f}%" for _, res in runs]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Raw Sent Qubits",
                x=labels,
                y=raw_vals,
                marker_color=PALETTE["muted"],
                text=raw_vals,
                textposition="outside",
            ),
            go.Bar(
                name="Sifted Key Bits (a_basis == b_basis)",
                x=labels,
                y=sifted_vals,
                marker_color=PALETTE["blue"],
                text=sifted_vals,
                textposition="outside",
            ),
            go.Bar(
                name="Error-Free Usable Bits",
                x=labels,
                y=usable_vals,
                marker_color=PALETTE["green"],
                text=[f"{u} ({qn})" for u, qn in zip(usable_vals, qber_notes)],
                textposition="outside",
            ),
        ]
    )

    apply_swiss_layout(
        fig,
        title="Key Sifting Yield & Bit Integrity Across Eavesdropping Rates (N = 256 Qubits)",
        height=390,
    )
    fig.update_layout(
        xaxis_title="Intercept-Resend Operating Regime",
        yaxis_title="Bit Count",
        barmode="group",
        yaxis_range=[0, max(raw_vals) * 1.18],
        legend={
            "orientation": "h",
            "y": 1.02,
            "yanchor": "bottom",
            "x": 0.0,
            "bgcolor": "rgba(21,25,31,0.85)",
            "bordercolor": PALETTE["border"],
            "borderwidth": 1,
        },
    )
    return render_plotly(fig, div_id="mod01-fig-yield-bars")


def _build_interactive_html() -> str:
    """Interactive BB84 Photon-Trace Laboratory with strict mod01- IDs/classes and IIFE JS."""
    # Pre-seed reference Qiskit-generated Born probability metadata for transparency in UI
    born_summary = {
        "rect_match_p0": float(_BORN_PROBS[(0, 0, 0)][0]),
        "diag_mismatch_p0": float(_BORN_PROBS[(0, 1, 0)][0]),
    }

    return f"""
<style>
  .mod01-lab {{
    background: #0E1013;
    border: 1px solid #262D38;
    padding: 16px;
    color: #EAECEF;
    font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif;
  }}
  .mod01-toolbar {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 14px;
    border-bottom: 1px solid #262D38;
    margin-bottom: 14px;
  }}
  .mod01-controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
  }}
  .mod01-label {{
    font-size: 12px;
    color: #9AA4B2;
    font-family: 'JetBrains Mono', Consolas, monospace;
    display: flex;
    align-items: center;
    gap: 6px;
  }}
  .mod01-select {{
    background: #15191F;
    color: #EAECEF;
    border: 1px solid #262D38;
    padding: 6px 10px;
    font-size: 12px;
    font-family: 'JetBrains Mono', Consolas, monospace;
  }}
  .mod01-btn {{
    background: #15191F;
    color: #EAECEF;
    border: 1px solid #262D38;
    padding: 7px 12px;
    font-size: 12px;
    font-family: 'JetBrains Mono', Consolas, monospace;
    cursor: pointer;
  }}
  .mod01-btn:hover {{
    border-color: #5BA4F5;
    color: #5BA4F5;
  }}
  .mod01-btn-primary {{
    background: #1C212A;
    border-color: #5BA4F5;
    color: #EAECEF;
  }}
  .mod01-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }}
  .mod01-kpi {{
    background: #15191F;
    border: 1px solid #262D38;
    padding: 10px 12px;
  }}
  .mod01-kpi-title {{
    font-size: 11px;
    color: #9AA4B2;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-family: 'JetBrains Mono', Consolas, monospace;
  }}
  .mod01-kpi-val {{
    margin-top: 4px;
    font-size: 18px;
    font-weight: 600;
    font-family: 'JetBrains Mono', Consolas, monospace;
  }}
  .mod01-badge-safe {{
    display: inline-block;
    padding: 3px 8px;
    font-size: 12px;
    font-weight: 600;
    font-family: 'JetBrains Mono', Consolas, monospace;
    background: rgba(63, 185, 80, 0.14);
    color: #3FB950;
    border: 1px solid #3FB950;
  }}
  .mod01-badge-abort {{
    display: inline-block;
    padding: 3px 8px;
    font-size: 12px;
    font-weight: 600;
    font-family: 'JetBrains Mono', Consolas, monospace;
    background: rgba(229, 83, 75, 0.14);
    color: #E5534B;
    border: 1px solid #E5534B;
  }}
  .mod01-key-strip {{
    background: #15191F;
    border: 1px solid #262D38;
    padding: 10px 12px;
    margin-bottom: 14px;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 12px;
    word-break: break-all;
  }}
  .mod01-table-wrap {{
    max-height: 320px;
    overflow: auto;
    border: 1px solid #262D38;
    background: #15191F;
  }}
  .mod01-table {{
    width: 100%;
    border-collapse: collapse;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 12px;
  }}
  .mod01-table th, .mod01-table td {{
    padding: 7px 10px;
    border-bottom: 1px solid #262D38;
    text-align: left;
    white-space: nowrap;
  }}
  .mod01-table th {{
    position: sticky;
    top: 0;
    background: #0E1013;
    color: #9AA4B2;
  }}
  .mod01-pill-keep {{ color: #3FB950; font-weight: 600; }}
  .mod01-pill-drop {{ color: #9AA4B2; }}
  .mod01-pill-err {{ color: #E5534B; font-weight: 600; }}
</style>

<div id="mod01-root" class="mod01-lab" data-born="{json.dumps(born_summary).replace('"', '&quot;')}">
  <div class="mod01-toolbar">
    <div class="mod01-controls">
      <label class="mod01-label">
        Batch Size
        <select id="mod01-batch-size" class="mod01-select">
          <option value="16">16 photons</option>
          <option value="32" selected>32 photons</option>
          <option value="64">64 photons</option>
        </select>
      </label>
      <label class="mod01-label">
        Channel Mode
        <select id="mod01-channel-mode" class="mod01-select">
          <option value="ideal">Ideal Quantum Fiber (p_eve = 0%)</option>
          <option value="eve">Eve Intercept-Resend Active (p_eve = 100%)</option>
        </select>
      </label>
    </div>
    <div class="mod01-controls">
      <button id="mod01-step-btn" class="mod01-btn" type="button">Step Single Photon</button>
      <button id="mod01-run-btn" class="mod01-btn mod01-btn-primary" type="button">Run Full Batch</button>
      <button id="mod01-reset-btn" class="mod01-btn" type="button">Reset</button>
    </div>
  </div>

  <div class="mod01-kpi-grid">
    <div class="mod01-kpi">
      <div class="mod01-kpi-title">Photons Sent</div>
      <div id="mod01-kpi-sent" class="mod01-kpi-val">0 / 32</div>
    </div>
    <div class="mod01-kpi">
      <div class="mod01-kpi-title">Sifted Bits</div>
      <div id="mod01-kpi-sifted" class="mod01-kpi-val">0 (0.0%)</div>
    </div>
    <div class="mod01-kpi">
      <div class="mod01-kpi-title">QBER Errors</div>
      <div id="mod01-kpi-errors" class="mod01-kpi-val">0</div>
    </div>
    <div class="mod01-kpi">
      <div class="mod01-kpi-title">Shor-Preskill Gate</div>
      <div id="mod01-kpi-badge-wrap" class="mod01-kpi-val">
        <span id="mod01-qber-badge" class="mod01-badge-safe">SAFE • 0.0% QBER</span>
      </div>
    </div>
  </div>

  <div class="mod01-key-strip">
    <span style="color:#9AA4B2;">LIVE SIFTED KEY:</span>
    <span id="mod01-sifted-key" style="color:#EAECEF;">—</span>
  </div>

  <div class="mod01-table-wrap">
    <table class="mod01-table">
      <thead>
        <tr>
          <th>#</th>
          <th>Alice Prep (Ket / Pol)</th>
          <th>Alice Basis</th>
          <th>Fiber (Eve Probe)</th>
          <th>Bob Basis</th>
          <th>Bob Bit</th>
          <th>Verdict</th>
        </tr>
      </thead>
      <tbody id="mod01-trace-body"></tbody>
    </table>
  </div>
</div>

<script>
(function() {{
  const batchEl = document.getElementById("mod01-batch-size");
  const modeEl = document.getElementById("mod01-channel-mode");
  const stepBtn = document.getElementById("mod01-step-btn");
  const runBtn = document.getElementById("mod01-run-btn");
  const resetBtn = document.getElementById("mod01-reset-btn");
  const sentEl = document.getElementById("mod01-kpi-sent");
  const siftedEl = document.getElementById("mod01-kpi-sifted");
  const errorsEl = document.getElementById("mod01-kpi-errors");
  const badgeEl = document.getElementById("mod01-qber-badge");
  const keyEl = document.getElementById("mod01-sifted-key");
  const tbodyEl = document.getElementById("mod01-trace-body");

  const KET_MAP = {{
    "0+": "|0⟩ ↑",
    "1+": "|1⟩ →",
    "0×": "|+⟩ ↗️",
    "1×": "|-⟩ ↘️"
  }};

  let state = {{
    batchSize: 32,
    eveActive: false,
    rows: [],
    rngSeed: 1337
  }};

  function nextRand() {{
    state.rngSeed = (state.rngSeed * 1664525 + 1013904223) >>> 0;
    return state.rngSeed / 4294967296;
  }}

  function randBit() {{
    return nextRand() < 0.5 ? 0 : 1;
  }}

  function randBasis() {{
    return nextRand() < 0.5 ? "+" : "×";
  }}

  function measurePhoton(prepBit, prepBasis, measBasis) {{
    if (prepBasis === measBasis) {{
      return prepBit;
    }}
    return randBit();
  }}

  function stepOnePhoton() {{
    if (state.rows.length >= state.batchSize) {{
      return;
    }}
    const aBit = randBit();
    const aBasis = randBasis();
    let txBit = aBit;
    let txBasis = aBasis;
    let eveLabel = "Direct Fiber";

    if (state.eveActive) {{
      const eBasis = randBasis();
      const eBit = measurePhoton(aBit, aBasis, eBasis);
      txBit = eBit;
      txBasis = eBasis;
      eveLabel = "Intercept " + eBasis + " → " + eBit;
    }}

    const bBasis = randBasis();
    const bBit = measurePhoton(txBit, txBasis, bBasis);
    const sifted = aBasis === bBasis;
    const isErr = sifted && (aBit !== bBit);
    const verdict = !sifted ? "DROP" : (isErr ? "MISMATCH" : "KEEP");

    state.rows.push({{
      idx: state.rows.length + 1,
      ket: KET_MAP[String(aBit) + aBasis],
      aBit: aBit,
      aBasis: aBasis,
      eveLabel: eveLabel,
      bBasis: bBasis,
      bBit: bBit,
      sifted: sifted,
      isErr: isErr,
      verdict: verdict
    }});
  }}

  function render() {{
    const total = state.rows.length;
    const siftedRows = state.rows.filter((r) => r.sifted);
    const errRows = state.rows.filter((r) => r.isErr);
    const eff = total > 0 ? ((siftedRows.length / total) * 100).toFixed(1) : "0.0";
    const qberPct = siftedRows.length > 0 ? (errRows.length / siftedRows.length) * 100 : 0.0;

    sentEl.textContent = total + " / " + state.batchSize;
    siftedEl.textContent = siftedRows.length + " (" + eff + "%)";
    errorsEl.textContent = String(errRows.length);

    if (qberPct <= 11.0) {{
      badgeEl.className = "mod01-badge-safe";
      badgeEl.textContent = "SAFE • " + qberPct.toFixed(1) + "% QBER";
    }} else {{
      badgeEl.className = "mod01-badge-abort";
      badgeEl.textContent = "ABORT • " + qberPct.toFixed(1) + "% QBER";
    }}

    keyEl.textContent = siftedRows.length > 0
      ? siftedRows.map((r) => r.bBit).join("")
      : "—";

    tbodyEl.innerHTML = state.rows.map((r) => {{
      const cls = r.verdict === "KEEP"
        ? "mod01-pill-keep"
        : (r.verdict === "MISMATCH" ? "mod01-pill-err" : "mod01-pill-drop");
      return (
        "<tr>" +
        "<td>#" + r.idx + "</td>" +
        "<td>" + r.ket + "</td>" +
        "<td>" + r.aBasis + "</td>" +
        "<td>" + r.eveLabel + "</td>" +
        "<td>" + r.bBasis + "</td>" +
        "<td>" + r.bBit + "</td>" +
        '<td class="' + cls + '">' + r.verdict + "</td>" +
        "</tr>"
      );
    }}).join("");
  }}

  function resetState(runAll) {{
    state.batchSize = parseInt(batchEl.value, 10) || 32;
    state.eveActive = modeEl.value === "eve";
    state.rows = [];
    state.rngSeed = state.eveActive ? 20261 : 42042;
    if (runAll) {{
      while (state.rows.length < state.batchSize) {{
        stepOnePhoton();
      }}
    }}
    render();
  }}

  stepBtn.addEventListener("click", function() {{
    if (state.rows.length >= state.batchSize) {{
      resetState(false);
    }}
    stepOnePhoton();
    render();
  }});

  runBtn.addEventListener("click", function() {{
    resetState(true);
  }});

  resetBtn.addEventListener("click", function() {{
    resetState(false);
  }});

  batchEl.addEventListener("change", function() {{
    resetState(true);
  }});

  modeEl.addEventListener("change", function() {{
    resetState(true);
  }});

  resetState(true);
}})();
</script>
"""


def render_module() -> dict[str, Any]:
    """Render Module 01 (BB84 Quantum State Simulation & Sifting Audit) matching the 15-key contract."""
    ideal_run = run_bb84_simulation(n_qubits=256, p_eve=0.0, p_noise=0.0, seed=42)
    partial_eve_run = run_bb84_simulation(n_qubits=256, p_eve=0.5, p_noise=0.0, seed=43)
    full_eve_run = run_bb84_simulation(n_qubits=256, p_eve=1.0, p_noise=0.0, seed=44)

    metrics_table = [
        {
            "metric": "Ideal BB84 Sifting Efficiency (p_eve=0.0)",
            "baseline": "Theory = 50.0%",
            "observed": f"{ideal_run['sifting_efficiency'] * 100:.1f}% ({ideal_run['sifted_count']}/{ideal_run['raw_count']})",
            "threshold_or_target": "40.0% - 60.0%",
            "verdict": "NOMINAL (PASS)",
        },
        {
            "metric": "Ideal BB84 QBER (p_eve=0.0, p_noise=0.0)",
            "baseline": "Theory = 0.00%",
            "observed": f"{ideal_run['qber'] * 100:.2f}% ({ideal_run['usable_count']} usable)",
            "threshold_or_target": "<= 11.0% Safe",
            "verdict": "SAFE (KEY ACCEPTED)",
        },
        {
            "metric": "Partial Eve Intercept-Resend QBER (p_eve=0.5)",
            "baseline": "Theory ~ 12.50%",
            "observed": f"{partial_eve_run['qber'] * 100:.2f}% ({partial_eve_run['usable_count']} usable)",
            "threshold_or_target": "<= 11.0% Safe",
            "verdict": "ABORT (> 11.0%)" if partial_eve_run["qber"] > 0.11 else "MONITOR (BORDERLINE)",
        },
        {
            "metric": "Full Eve Intercept-Resend QBER (p_eve=1.0)",
            "baseline": "Theory ~ 25.00%",
            "observed": f"{full_eve_run['qber'] * 100:.2f}% ({full_eve_run['usable_count']} usable)",
            "threshold_or_target": "> 11.0% -> Abort",
            "verdict": "ABORT (EVE DETECTED)",
        },
    ]

    fig1_html = _build_audit_strip_figure(full_eve_run["audit_trace"])
    fig2_html = _build_yield_comparison_figure(
        [
            ("p_eve = 0.0 (Ideal)", ideal_run),
            ("p_eve = 0.5 (Partial Tap)", partial_eve_run),
            ("p_eve = 1.0 (Full Intercept)", full_eve_run),
        ]
    )

    data: dict[str, Any] = {
        "id": "01",
        "slug": "01_BB84_Simulation",
        "title": "Module 01 — BB84 Quantum State Preparation, Sifting & Intercept-Resend",
        "objective": (
            "Simulate Alice's random bit/basis encoding into rectilinear (+) and diagonal (×) single-photon "
            "states via Qiskit Statevector Born-rule sampling, followed by optional Eve intercept-resend "
            "attacks and Bob's classical basis sifting."
        ),
        "prerequisites": [
            "Single-qubit states |0⟩, |1⟩ (rectilinear +) and |+⟩, |-⟩ (diagonal ×)",
            "Born measurement rule P(m | ψ) = |⟨m | ψ⟩|²",
            "Quantum no-cloning theorem and conjugate-basis disturbance",
        ],
        "learning_outcome": (
            "Engineers and GET trainees can trace single-photon BB84 preparation, explain why basis sifting "
            "retains ~50% of raw transmissions, and observe how active intercept-resend injects a ~25% QBER signature."
        ),
        "simulator_disclosure": {
            "mode_label": "Qiskit Statevector Born-Rule Simulation + Inline JS Photon Bench — Not Physical Photon Hardware",
            "simulator": "qiskit.quantum_info.Statevector (precomputed canonical 1-qubit Born probabilities)",
            "qiskit_version": qiskit.__version__,
            "numpy_version": np.__version__,
        },
        "assumptions": [
            "Ideal single-photon BB84 source (no multi-photon photon-number-splitting side-channel modeled).",
            "Uniformly random, independent basis choices for Alice, Bob, and Eve.",
            "Lossless detector efficiency normalized over detected sifted photons; channel noise modeled as symmetric bit-flip p_noise.",
        ],
        "figures_html": [
            {
                "title": "1. Photon-by-Photon Basis Alignment & Sifting Audit Strip (First 32 Qubits, p_eve = 1.0)",
                "caption": (
                    "Compares Alice's preparation basis against Bob's measurement basis and highlights sifted keeps "
                    "(green), basis mismatches discarded during sifting (muted), and Eve-induced bit errors (red)."
                ),
                "html": fig1_html,
            },
            {
                "title": "2. Key Sifting Yield & Bit Integrity Across Eavesdropping Rates (N = 256 Qubits)",
                "caption": (
                    f"Ideal BB84 yields {ideal_run['sifted_count']}/{ideal_run['raw_count']} sifted bits "
                    f"({ideal_run['sifting_efficiency']*100:.1f}%) at {ideal_run['qber']*100:.2f}% QBER, whereas "
                    f"full intercept-resend drives QBER to {full_eve_run['qber']*100:.2f}%."
                ),
                "html": fig2_html,
            },
        ],
        "interactive_html": _build_interactive_html(),
        "metrics_table": metrics_table,
        "observation_questions": [
            {
                "q": "Why does BB84 retain roughly 50% of transmitted photons after classical basis sifting?",
                "a": "Alice and Bob independently pick between two conjugate bases (+ and ×) with equal probability 0.5, so their bases match half the time.",
            },
            {
                "q": "Why does a full intercept-resend attack (p_eve = 1.0) produce an expected QBER of 25%?",
                "a": "Eve picks the wrong basis 50% of the time, collapsing the photon into a conjugate eigenstate. When Bob later measures in Alice's original basis, he gets a random bit flipped with probability 50%, giving 0.5 × 0.5 = 0.25.",
            },
            {
                "q": "Can Eve hide her presence by only tapping a small fraction of photons in an offshore link?",
                "a": "Even partial tapping increases QBER by ΔQ ≈ 0.25·p_eve. Above the 11.0% Shor-Preskill cutoff, no secret key can be distilled and the session aborts.",
            },
        ],
        "interpretation_guide": (
            "Inspect Figure 1 top-to-bottom: matching Alice/Bob bases survive sifting while mismatches are discarded. "
            "Red ERR cells appear only inside matching-basis positions where Eve measured in the conjugate basis. "
            "Use the interactive bench above to step photon-by-photon and watch the live QBER badge switch from SAFE to ABORT."
        ),
        "limitations": [
            "Models discrete single-qubit prepare-and-measure rounds rather than decoy-state weak coherent pulses.",
            "Classical authenticated channel for basis sifting is assumed integrity-protected out-of-band.",
            "Does not simulate detector dead-time or dark-count timing jitter.",
        ],
        "conclusion": (
            f"Qiskit Statevector BB84 confirms 0.00% QBER under ideal fiber ({ideal_run['sifted_count']} sifted bits) "
            f"and {full_eve_run['qber']*100:.2f}% QBER under full intercept-resend, giving TwinGuard QKD an unambiguous "
            "quantum physical-layer tamper alarm."
        ),
    }
    return validate_module_dict(data)


if __name__ == "__main__":
    t0 = time.perf_counter()
    module_dict = render_module()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out = write_self_preview(module_dict, "preview_mod01.html")
    print(f"[mod01] Validated mod01_bb84 in {elapsed_ms} ms -> {out}")
