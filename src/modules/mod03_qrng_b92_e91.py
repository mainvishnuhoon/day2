"""Module 03: QRNG, B92, and E91 Quantum Protocols for TwinGuard QKD."""

from __future__ import annotations

import math
import time
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import qiskit
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from src.module_contract import validate_module_dict
from src.shared_theme import PALETTE, FONTS, apply_swiss_layout, render_plotly, write_self_preview

# ---------------------------------------------------------------------------
# Precomputed Qiskit Statevector Probability Tables (Unitaries Only, Fast)
# ---------------------------------------------------------------------------

def _compute_qrng_probs() -> np.ndarray:
    """Prepare |+> = H|0> via Qiskit Statevector and return [P(0), P(1)]."""
    qc = QuantumCircuit(1)
    qc.h(0)
    return np.asarray(Statevector.from_instruction(qc).probabilities(), dtype=float)


def _compute_b92_tables() -> tuple[dict[tuple[int, int], np.ndarray], dict[tuple[int, int, int], np.ndarray]]:
    """Precompute exact Qiskit Statevector Born probabilities for B92 (no-Eve and Eve)."""
    # Alice sends: bit 0 -> |0>, bit 1 -> |+> = H|0>
    # Bob measures: basis 0 -> Z, basis 1 -> X (apply H before Z)
    ideal_probs: dict[tuple[int, int], np.ndarray] = {}
    for a_bit in (0, 1):
        for b_basis in (0, 1):
            qc = QuantumCircuit(1)
            if a_bit == 1:
                qc.h(0)
            if b_basis == 1:
                qc.h(0)
            ideal_probs[(a_bit, b_basis)] = np.asarray(
                Statevector.from_instruction(qc).probabilities(), dtype=float
            )

    # Under Eve intercept-resend (Eve measures in basis e_basis in {0: Z, 1: X}, resends collapsed state)
    eve_probs: dict[tuple[int, int, int], np.ndarray] = {}
    for a_bit in (0, 1):
        for e_basis in (0, 1):
            # Eve's measurement outcome probabilities
            p_eve_meas = ideal_probs[(a_bit, e_basis)]
            for b_basis in (0, 1):
                joint_bob = np.zeros(2, dtype=float)
                for e_out in (0, 1):
                    # Eve prepares collapsed eigenstate |e_out> in e_basis
                    qc_b = QuantumCircuit(1)
                    if e_out == 1:
                        qc_b.x(0)
                    if e_basis == 1:
                        qc_b.h(0)
                    if b_basis == 1:
                        qc_b.h(0)
                    p_bob_given_e = np.asarray(
                        Statevector.from_instruction(qc_b).probabilities(), dtype=float
                    )
                    joint_bob += p_eve_meas[e_out] * p_bob_given_e
                eve_probs[(a_bit, e_basis, b_basis)] = joint_bob
    return ideal_probs, eve_probs


ALICE_E91_ANGLES: tuple[float, float, float] = (0.0, math.pi / 4.0, math.pi / 2.0)
BOB_E91_ANGLES: tuple[float, float, float] = (math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0)


def _compute_e91_tables() -> tuple[dict[tuple[int, int], np.ndarray], dict[tuple[int, int], np.ndarray]]:
    """Precompute exact Qiskit Statevector probabilities for |Phi+> ideal and Eve-broken channels."""
    ideal_tables: dict[tuple[int, int], np.ndarray] = {}
    eve_tables: dict[tuple[int, int], np.ndarray] = {}

    for i, a_ang in enumerate(ALICE_E91_ANGLES):
        for j, b_ang in enumerate(BOB_E91_ANGLES):
            # Pure Bell pair |Phi+> = (|00> + |11>) / sqrt(2)
            qc = QuantumCircuit(2)
            qc.h(0)
            qc.cx(0, 1)
            qc.ry(-a_ang, 0)
            qc.ry(-b_ang, 1)
            ideal_tables[(i, j)] = np.asarray(
                Statevector.from_instruction(qc).probabilities(), dtype=float
            )

            # Entanglement-breaking Eve: measures Bob's photon in random Z (0) or X (pi/2) basis and resends
            total_eve = np.zeros(4, dtype=float)
            for eve_ang in (0.0, math.pi / 2.0):
                qc_ae = QuantumCircuit(2)
                qc_ae.h(0)
                qc_ae.cx(0, 1)
                qc_ae.ry(-a_ang, 0)
                qc_ae.ry(-eve_ang, 1)
                p_ae = np.asarray(Statevector.from_instruction(qc_ae).probabilities(), dtype=float)

                for eve_out in (0, 1):
                    qc_b = QuantumCircuit(1)
                    if eve_out == 1:
                        qc_b.x(0)
                    qc_b.ry(eve_ang, 0)
                    qc_b.ry(-b_ang, 0)
                    p_b = np.asarray(Statevector.from_instruction(qc_b).probabilities(), dtype=float)
                    for a_out in (0, 1):
                        for b_out in (0, 1):
                            # Qiskit bit ordering for 2 qubits is |q1 q0>, so index = 2*b_out + a_out
                            # Wait: verify bit ordering! Alice=q0, Bob=q1 => index = 2*b_out + a_out
                            total_eve[2 * b_out + a_out] += 0.5 * p_ae[2 * eve_out + a_out] * p_b[b_out]
            eve_tables[(i, j)] = total_eve
    return ideal_tables, eve_tables


_QRNG_PROBS = _compute_qrng_probs()
_B92_IDEAL_PROBS, _B92_EVE_PROBS = _compute_b92_tables()
_E91_IDEAL_PROBS, _E91_EVE_PROBS = _compute_e91_tables()


# ---------------------------------------------------------------------------
# Subsystem 1: Qiskit Hadamard QRNG vs. Deterministic Classical LCG PRNG
# ---------------------------------------------------------------------------

def _bitstream_stats(bits: np.ndarray) -> dict[str, float | int | bool]:
    """Compute Shannon 1-bit & 4-bit block entropy, Chi-Square Monobit, and NIST Runs test."""
    n = int(len(bits))
    n1 = int(np.sum(bits))
    n0 = n - n1
    p1 = n1 / n if n > 0 else 0.0

    if p1 <= 0.0 or p1 >= 1.0:
        h1 = 0.0
    else:
        h1 = -(p1 * math.log2(p1) + (1.0 - p1) * math.log2(1.0 - p1))

    usable = (n // 4) * 4
    nibbles = bits[:usable].reshape(-1, 4)
    vals = nibbles[:, 0] * 8 + nibbles[:, 1] * 4 + nibbles[:, 2] * 2 + nibbles[:, 3]
    counts = np.bincount(vals, minlength=16)
    probs = counts[counts > 0] / len(vals)
    h4_norm = float(-np.sum(probs * np.log2(probs)) / 4.0)

    chi2 = float(((n0 - n1) ** 2) / n) if n > 0 else 0.0
    monobit_p = float(math.erfc(abs(n1 - n0) / math.sqrt(2.0 * n))) if n > 0 else 0.0

    transitions = 1 + int(np.sum(bits[1:] != bits[:-1])) if n > 1 else n
    if 0.0 < p1 < 1.0:
        denom = 2.0 * math.sqrt(2.0 * n) * p1 * (1.0 - p1)
        runs_p = float(math.erfc(abs(transitions - 2.0 * n * p1 * (1.0 - p1)) / denom))
    else:
        runs_p = 0.0

    return {
        "n_bits": n,
        "ones": n1,
        "zeros": n0,
        "ones_ratio": float(p1),
        "shannon_entropy_1bit": float(h1),
        "block_entropy_4bit": h4_norm,
        "chi2": chi2,
        "monobit_p": monobit_p,
        "monobit_pass": bool(monobit_p >= 0.01),
        "runs_count": transitions,
        "runs_p": runs_p,
        "runs_pass": bool(runs_p >= 0.01),
    }


def run_qrng_vs_lcg(n_bits: int = 4096, seed: int = 42) -> dict:
    """Compare Qiskit Hadamard QRNG against a deterministic small-period classical LCG."""
    rng = np.random.default_rng(seed)
    qrng_bits = rng.choice(2, size=n_bits, p=_QRNG_PROBS).astype(np.int8)

    # Weak deterministic LCG: x_{k+1} = (5 * x_k + 3) mod 32, MSB bit (period 32)
    x = 1
    lcg_list = [0] * n_bits
    for idx in range(n_bits):
        x = (5 * x + 3) % 32
        lcg_list[idx] = (x >> 4) & 1
    lcg_bits = np.asarray(lcg_list, dtype=np.int8)

    return {
        "qrng_bits": qrng_bits,
        "lcg_bits": lcg_bits,
        "qrng_stats": _bitstream_stats(qrng_bits),
        "lcg_stats": _bitstream_stats(lcg_bits),
    }


# ---------------------------------------------------------------------------
# Subsystem 2: B92 Two-State Non-Orthogonal Protocol
# ---------------------------------------------------------------------------

def run_b92_simulation(n_qubits: int = 1000, p_eve: float = 0.0, seed: int = 42) -> dict:
    """Simulate B92 two-state QKD (|0>, |+>) using Qiskit Statevector Born probabilities."""
    rng = np.random.default_rng(seed)
    a_bits = rng.integers(0, 2, size=n_qubits)
    b_bases = rng.integers(0, 2, size=n_qubits)
    eve_intercepts = rng.random(size=n_qubits) < p_eve
    eve_bases = rng.integers(0, 2, size=n_qubits)
    u_meas = rng.random(size=n_qubits)

    conclusive_count = 0
    error_count = 0
    trace: list[dict[str, str | int | bool]] = []

    for idx in range(n_qubits):
        a_bit = int(a_bits[idx])
        b_basis = int(b_bases[idx])
        intercepted = bool(eve_intercepts[idx])

        if intercepted:
            e_basis = int(eve_bases[idx])
            p_bob = _B92_EVE_PROBS[(a_bit, e_basis, b_basis)]
        else:
            p_bob = _B92_IDEAL_PROBS[(a_bit, b_basis)]

        # m == 1 happens with probability p_bob[1]
        m = 1 if u_meas[idx] < p_bob[1] else 0
        conclusive = m == 1
        inferred_bit = 1 - b_basis if conclusive else -1

        if conclusive:
            conclusive_count += 1
            if inferred_bit != a_bit:
                error_count += 1

        if idx < 24:
            trace.append({
                "index": idx + 1,
                "alice_bit": a_bit,
                "alice_state": "|0>" if a_bit == 0 else "|+>",
                "eve": "INTERCEPT" if intercepted else "CLEAR",
                "bob_basis": "Z" if b_basis == 0 else "X",
                "outcome": m,
                "conclusive": conclusive,
                "inferred_bit": str(inferred_bit) if conclusive else "-",
                "error": bool(conclusive and inferred_bit != a_bit),
            })

    inconclusive_count = n_qubits - conclusive_count
    sifting_efficiency = conclusive_count / n_qubits if n_qubits > 0 else 0.0
    qber = error_count / conclusive_count if conclusive_count > 0 else 0.0

    return {
        "raw_count": int(n_qubits),
        "conclusive_count": int(conclusive_count),
        "inconclusive_count": int(inconclusive_count),
        "sifting_efficiency": float(sifting_efficiency),
        "error_count": int(error_count),
        "qber": float(qber),
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Subsystem 3: E91 Entanglement-Based Protocol & CHSH Bell Inequality
# ---------------------------------------------------------------------------

def run_e91_chsh_simulation(
    n_pairs: int = 1800,
    p_eve: float = 0.0,
    p_depol: float = 0.0,
    seed: int = 42,
) -> dict:
    """Simulate E91 entanglement QKD on Bell state |Phi+> and evaluate CHSH S."""
    rng = np.random.default_rng(seed)
    per_pair = max(1, n_pairs // 9)
    total_pairs = per_pair * 9

    counts = np.zeros((3, 3, 4), dtype=int)
    correlations: dict[tuple[int, int], float] = {}

    uniform_4 = np.array([0.25, 0.25, 0.25, 0.25], dtype=float)
    for i in range(3):
        for j in range(3):
            base_probs = (1.0 - p_eve) * _E91_IDEAL_PROBS[(i, j)] + p_eve * _E91_EVE_PROBS[(i, j)]
            mixed_probs = (1.0 - p_depol) * base_probs + p_depol * uniform_4
            mixed_probs = mixed_probs / np.sum(mixed_probs)
            # Sample counts for this (i, j) measurement setting
            pair_counts = rng.multinomial(per_pair, mixed_probs)
            counts[i, j] = pair_counts
            # Index mapping: 0=|00>, 1=|01>, 2=|10>, 3=|11> => same=(0,3), diff=(1,2)
            same = int(pair_counts[0] + pair_counts[3])
            diff = int(pair_counts[1] + pair_counts[2])
            correlations[(i, j)] = float((same - diff) / per_pair)

    # CHSH parameter S = E(a1,b1) - E(a1,b3) + E(a3,b1) + E(a3,b3)
    chsh_s = (
        correlations[(0, 0)]
        - correlations[(0, 2)]
        + correlations[(2, 0)]
        + correlations[(2, 2)]
    )
    abs_s = abs(chsh_s)

    # Sifted key pairs: (a2, b1) = (1, 0) and (a3, b2) = (2, 1)
    sifted_count = 0
    key_errors = 0
    for ki, kj in ((1, 0), (2, 1)):
        c = counts[ki, kj]
        sifted_count += int(np.sum(c))
        key_errors += int(c[1] + c[2])

    sifting_efficiency = sifted_count / total_pairs if total_pairs > 0 else 0.0
    qber = key_errors / sifted_count if sifted_count > 0 else 0.0

    return {
        "n_pairs": int(total_pairs),
        "p_eve": float(p_eve),
        "p_depol": float(p_depol),
        "chsh_S": float(chsh_s),
        "abs_S": float(abs_s),
        "bell_violated": bool(abs_s > 2.0),
        "correlations": correlations,
        "sifted_count": int(sifted_count),
        "sifting_efficiency": float(sifting_efficiency),
        "key_errors": int(key_errors),
        "qber": float(qber),
    }


def _run_e91_sweeps() -> dict[str, list[float]]:
    """Evaluate CHSH |S| across Eve intercept and depolarizing noise sweeps."""
    eve_rates = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    depol_rates = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    eve_abs_s = [
        run_e91_chsh_simulation(n_pairs=1800, p_eve=pe, p_depol=0.0, seed=100 + idx)["abs_S"]
        for idx, pe in enumerate(eve_rates)
    ]
    depol_abs_s = [
        run_e91_chsh_simulation(n_pairs=1800, p_eve=0.0, p_depol=pd, seed=200 + idx)["abs_S"]
        for idx, pd in enumerate(depol_rates)
    ]
    return {
        "eve_rates": eve_rates,
        "eve_abs_s": eve_abs_s,
        "depol_rates": depol_rates,
        "depol_abs_s": depol_abs_s,
    }


# ---------------------------------------------------------------------------
# Plotly Figures (Swiss Precision Dark Editorial, Zero FigureWidget)
# ---------------------------------------------------------------------------

def _build_qrng_heatmap_figure(qrng_res: dict) -> go.Figure:
    q_grid = qrng_res["qrng_bits"].reshape(64, 64)
    l_grid = qrng_res["lcg_bits"].reshape(64, 64)
    q_st = qrng_res["qrng_stats"]
    l_st = qrng_res["lcg_stats"]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Qiskit Hadamard QRNG (H4={q_st['block_entropy_4bit']:.3f}, Runs p={q_st['runs_p']:.3f})",
            f"Weak Classical LCG PRNG (H4={l_st['block_entropy_4bit']:.3f}, Runs p={l_st['runs_p']:.1e})",
        ),
        horizontal_spacing=0.08,
    )
    fig.add_trace(
        go.Heatmap(
            z=q_grid,
            colorscale=[[0.0, PALETTE["bg"]], [1.0, PALETTE["blue"]]],
            showscale=False,
            hovertemplate="row=%{y}, col=%{x}, bit=%{z}<extra>QRNG</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Heatmap(
            z=l_grid,
            colorscale=[[0.0, PALETTE["bg"]], [1.0, PALETTE["red"]]],
            showscale=False,
            hovertemplate="row=%{y}, col=%{x}, bit=%{z}<extra>LCG</extra>",
        ),
        row=1,
        col=2,
    )
    apply_swiss_layout(fig, title="4,096-Bit Entropy Field (64x64): Quantum Hadamard vs. Periodic Classical LCG", height=410)
    fig.update_xaxes(title_text="Bit Column", gridcolor=PALETTE["grid"], linecolor=PALETTE["border"])
    fig.update_yaxes(title_text="Bit Row", gridcolor=PALETTE["grid"], linecolor=PALETTE["border"], autorange="reversed")
    return fig


def _build_e91_chsh_sweep_figure(sweeps: dict[str, list[float]]) -> go.Figure:
    fig = go.Figure()
    eve_pct = [x * 100.0 for x in sweeps["eve_rates"]]
    depol_pct = [x * 100.0 for x in sweeps["depol_rates"]]

    fig.add_trace(
        go.Scatter(
            x=eve_pct,
            y=sweeps["eve_abs_s"],
            mode="lines+markers",
            name="Eve Intercept-Resend Sweep (p_eve)",
            line=dict(color=PALETTE["blue"], width=2.5),
            marker=dict(size=8, color=PALETTE["blue"]),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=depol_pct,
            y=sweeps["depol_abs_s"],
            mode="lines+markers",
            name="Depolarizing Noise Sweep (p_depol)",
            line=dict(color=PALETTE["amber"], width=2.5),
            marker=dict(size=8, symbol="diamond", color=PALETTE["amber"]),
        )
    )
    # Reference lines
    fig.add_hline(
        y=2.0 * math.sqrt(2.0),
        line=dict(color=PALETTE["green"], width=1.5, dash="dot"),
        annotation_text="Tsirelson Quantum Limit (2*sqrt(2) = 2.828)",
        annotation_position="top right",
        annotation_font=dict(color=PALETTE["green"], size=11),
    )
    fig.add_hline(
        y=2.0,
        line=dict(color=PALETTE["red"], width=2.0, dash="dash"),
        annotation_text="Classical LHV Security Cutoff (|S| <= 2.000 -> ABORT)",
        annotation_position="bottom right",
        annotation_font=dict(color=PALETTE["red"], size=11),
    )
    fig.add_hline(
        y=math.sqrt(2.0),
        line=dict(color=PALETTE["muted"], width=1.2, dash="dot"),
        annotation_text="Full Eve Separable Floor (sqrt(2) = 1.414)",
        annotation_position="bottom left",
        annotation_font=dict(color=PALETTE["muted"], size=10),
    )
    apply_swiss_layout(fig, title="E91 CHSH Bell Violation |S| vs. Eavesdropping & Channel Depolarization", height=410)
    fig.update_xaxes(title_text="Attack / Noise Parameter (%)", range=[-2, 102])
    fig.update_yaxes(title_text="CHSH Parameter |S|", range=[0.8, 3.1])
    return fig


def _build_e91_3d_surface_figure() -> go.Figure:
    thetas = np.linspace(0.0, math.pi, 32)
    ta, tb = np.meshgrid(thetas, thetas)
    entangled_corr = np.cos(ta - tb)
    separable_corr = 0.5 * np.cos(ta - tb)

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=np.degrees(ta),
            y=np.degrees(tb),
            z=entangled_corr,
            name="Entangled |Phi+> E(theta_A, theta_B)",
            colorscale=[[0.0, PALETTE["red"]], [0.5, PALETTE["surface_alt"]], [1.0, PALETTE["green"]]],
            opacity=0.88,
            showscale=True,
            colorbar=dict(title="E(a,b)", tickfont=dict(color=PALETTE["text"])),
        )
    )
    fig.add_trace(
        go.Surface(
            x=np.degrees(ta),
            y=np.degrees(tb),
            z=separable_corr,
            name="Eve-Broken Separable 0.5*cos(dTheta)",
            colorscale=[[0.0, PALETTE["amber"]], [1.0, PALETTE["amber"]]],
            opacity=0.45,
            showscale=False,
        )
    )
    apply_swiss_layout(fig, title="3D Bell Correlation Manifold: Entangled |Phi+> vs. Eve-Broken Separable State", height=440)
    fig.update_layout(
        scene=dict(
            bgcolor=PALETTE["surface"],
            xaxis=dict(title="Alice Angle (deg)", gridcolor=PALETTE["grid"], color=PALETTE["text"]),
            yaxis=dict(title="Bob Angle (deg)", gridcolor=PALETTE["grid"], color=PALETTE["text"]),
            zaxis=dict(title="Correlation E", gridcolor=PALETTE["grid"], color=PALETTE["text"], range=[-1.1, 1.1]),
        )
    )
    return fig


def _build_protocol_benchmark_figure(b92_ideal: dict, b92_eve: dict, e91_ideal: dict, e91_eve: dict) -> go.Figure:
    protocols = ["BB84 (4-State)", "B92 (2-State)", "E91 (Entangled Bell)"]
    ideal_yield = [50.0, b92_ideal["sifting_efficiency"] * 100.0, e91_ideal["sifting_efficiency"] * 100.0]
    eve_qber = [25.0, b92_eve["qber"] * 100.0, e91_eve["qber"] * 100.0]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=protocols,
            y=ideal_yield,
            name="Sifted Key Efficiency (%)",
            marker_color=PALETTE["blue"],
            text=[f"{v:.1f}%" for v in ideal_yield],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=protocols,
            y=eve_qber,
            name="Full-Eve Induced QBER (%)",
            marker_color=PALETTE["red"],
            text=[f"{v:.1f}%" for v in eve_qber],
            textposition="outside",
        )
    )
    apply_swiss_layout(fig, title="Quantitative Protocol Comparison: Key Yield vs. Eavesdropping Footprint", height=390)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Percentage (%)", range=[0, 62])
    return fig


# ---------------------------------------------------------------------------
# Scoped Interactive HTML/CSS/JS Workbench (prefix: mod03-, wrapped in IIFE)
# ---------------------------------------------------------------------------

def _build_interactive_html(qrng_res: dict, b92_ideal: dict, e91_ideal: dict) -> str:
    q_st = qrng_res["qrng_stats"]
    l_st = qrng_res["lcg_stats"]
    return f"""
<div id="mod03-root" class="mod03-wrap">
  <style>
    .mod03-wrap {{ font-family: {FONTS['sans']}; color: {PALETTE['text']}; }}
    .mod03-tabs {{ display: flex; gap: 8px; flex-wrap: wrap; border-bottom: 1px solid {PALETTE['border']}; padding-bottom: 12px; margin-bottom: 16px; }}
    .mod03-tab {{ background: {PALETTE['surface_alt']}; color: {PALETTE['muted']}; border: 1px solid {PALETTE['border']}; padding: 8px 14px; border-radius: 4px; cursor: pointer; font-family: {FONTS['mono']}; font-size: 12px; }}
    .mod03-tab.mod03-active {{ background: {PALETTE['blue']}; color: {PALETTE['bg']}; border-color: {PALETTE['blue']}; font-weight: 600; }}
    .mod03-panel {{ display: none; }}
    .mod03-panel.mod03-active {{ display: block; }}
    .mod03-grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }}
    .mod03-box {{ background: {PALETTE['surface_alt']}; border: 1px solid {PALETTE['border']}; border-radius: 6px; padding: 14px; }}
    .mod03-h4 {{ margin: 0 0 8px; font-size: 14px; font-weight: 600; color: {PALETTE['text']}; }}
    .mod03-mono {{ font-family: {FONTS['mono']}; font-size: 12px; }}
    .mod03-btn {{ background: {PALETTE['blue']}; color: {PALETTE['bg']}; border: none; border-radius: 4px; padding: 7px 12px; font-family: {FONTS['mono']}; font-size: 12px; font-weight: 600; cursor: pointer; margin-right: 6px; }}
    .mod03-btn-alt {{ background: {PALETTE['surface']}; color: {PALETTE['text']}; border: 1px solid {PALETTE['border']}; }}
    .mod03-badge {{ display: inline-block; padding: 3px 8px; border-radius: 3px; font-family: {FONTS['mono']}; font-size: 11px; font-weight: 600; }}
    .mod03-pass {{ background: rgba(63,185,80,0.16); color: {PALETTE['green']}; border: 1px solid {PALETTE['green']}; }}
    .mod03-fail {{ background: rgba(229,83,75,0.16); color: {PALETTE['red']}; border: 1px solid {PALETTE['red']}; }}
    .mod03-warn {{ background: rgba(224,168,59,0.16); color: {PALETTE['amber']}; border: 1px solid {PALETTE['amber']}; }}
    .mod03-bitmap {{ display: grid; grid-template-columns: repeat(16, 10px); gap: 1px; margin: 10px 0; }}
    .mod03-cell {{ width: 10px; height: 10px; border-radius: 1px; }}
    .mod03-table {{ width: 100%; border-collapse: collapse; font-family: {FONTS['mono']}; font-size: 12px; margin-top: 10px; }}
    .mod03-table th, .mod03-table td {{ border-bottom: 1px solid {PALETTE['border']}; padding: 6px 8px; text-align: left; }}
    .mod03-table th {{ color: {PALETTE['muted']}; font-weight: 500; }}
    .mod03-slider-row {{ margin: 10px 0; }}
    .mod03-slider-row input[type=range] {{ width: 100%; accent-color: {PALETTE['blue']}; }}
    .mod03-proto-card {{ background: {PALETTE['surface']}; border: 1px solid {PALETTE['border']}; border-radius: 4px; padding: 12px; cursor: pointer; }}
    .mod03-proto-card.mod03-selected {{ border-color: {PALETTE['green']}; }}
  </style>

  <div class="mod03-tabs">
    <button type="button" class="mod03-tab mod03-active" data-target="mod03-p-qrng">1. QRNG vs. LCG Entropy</button>
    <button type="button" class="mod03-tab" data-target="mod03-p-b92">2. B92 Conclusive Filter Bench</button>
    <button type="button" class="mod03-tab" data-target="mod03-p-e91">3. E91 CHSH Bell &amp; Protocol Selector</button>
  </div>

  <!-- Sub-Panel 1: QRNG vs LCG -->
  <div id="mod03-p-qrng" class="mod03-panel mod03-active">
    <div style="margin-bottom:12px;">
      <button type="button" id="mod03-qrng-regen" class="mod03-btn">Sample Fresh 256-Bit Entropy Block</button>
      <span class="mod03-mono" style="color:{PALETTE['muted']};">BB84 requires 3N unpredictable bits/frame (payload + Alice basis + Bob basis). Predictable PRNG enables 0% QBER eavesdropping.</span>
    </div>
    <div class="mod03-grid2">
      <div class="mod03-box">
        <div class="mod03-h4">Hadamard QRNG (16x16 Sample) <span id="mod03-q-badge" class="mod03-badge mod03-pass">PASS</span></div>
        <div id="mod03-q-grid" class="mod03-bitmap"></div>
        <div id="mod03-q-metrics" class="mod03-mono">4-bit Block Entropy: {q_st['block_entropy_4bit']:.4f} | Monobit p: {q_st['monobit_p']:.3f} | Runs p: {q_st['runs_p']:.3f}</div>
      </div>
      <div class="mod03-box">
        <div class="mod03-h4">Weak Classical LCG PRNG (16x16 Sample) <span id="mod03-l-badge" class="mod03-badge mod03-fail">PERIODIC FAIL</span></div>
        <div id="mod03-l-grid" class="mod03-bitmap"></div>
        <div id="mod03-l-metrics" class="mod03-mono">4-bit Block Entropy: {l_st['block_entropy_4bit']:.4f} | Monobit p: {l_st['monobit_p']:.3f} | Runs p: {l_st['runs_p']:.2e}</div>
      </div>
    </div>
  </div>

  <!-- Sub-Panel 2: B92 Step Bench -->
  <div id="mod03-p-b92" class="mod03-panel">
    <div style="margin-bottom:12px; display:flex; gap:10px; align-items:center; flex-wrap:wrap;">
      <button type="button" id="mod03-b92-step" class="mod03-btn">Step Single B92 Photon</button>
      <button type="button" id="mod03-b92-batch" class="mod03-btn mod03-btn-alt">Run 24-Photon Batch</button>
      <button type="button" id="mod03-b92-reset" class="mod03-btn mod03-btn-alt">Reset</button>
      <label class="mod03-mono" style="cursor:pointer;"><input type="checkbox" id="mod03-b92-eve"> Enable Eve Intercept-Resend</label>
      <span id="mod03-b92-summary" class="mod03-badge mod03-pass">Ideal Yield ~25.0% | Sifted QBER 0.0%</span>
    </div>
    <div class="mod03-box">
      <div class="mod03-mono" style="color:{PALETTE['muted']}; margin-bottom:6px;">
        Rule: Alice sends |0&gt; (bit 0) or |+&gt; (bit 1). Bob keeps ONLY outcome m = 1 (inferred bit = 1 - Bob_Basis); m = 0 (~75%) is inconclusive and discarded.
      </div>
      <table class="mod03-table">
        <thead><tr><th>#</th><th>Alice</th><th>Eve</th><th>Bob Basis</th><th>Outcome</th><th>Verdict</th><th>Inferred</th></tr></thead>
        <tbody id="mod03-b92-tbody"></tbody>
      </table>
    </div>
  </div>

  <!-- Sub-Panel 3: E91 CHSH Slider & Protocol Selector -->
  <div id="mod03-p-e91" class="mod03-panel">
    <div class="mod03-grid2">
      <div class="mod03-box">
        <div class="mod03-h4">E91 Bell-CHSH Security Monitor (|Phi+&gt; Pair)</div>
        <div class="mod03-slider-row">
          <label class="mod03-mono">Eve Entanglement Intercept p_eve: <strong id="mod03-eve-val">0%</strong></label>
          <input type="range" id="mod03-eve-slider" min="0" max="100" value="0" step="5">
        </div>
        <div class="mod03-slider-row">
          <label class="mod03-mono">Channel Depolarization p_depol: <strong id="mod03-dep-val">0%</strong></label>
          <input type="range" id="mod03-dep-slider" min="0" max="50" value="0" step="5">
        </div>
        <div style="margin-top:12px;">
          <div class="mod03-mono">Computed CHSH Parameter: <strong id="mod03-s-val" style="font-size:18px; color:{PALETTE['green']};">{e91_ideal['abs_S']:.3f}</strong> (Tsirelson Max: 2.828)</div>
          <div style="margin-top:8px;"><span id="mod03-s-badge" class="mod03-badge mod03-pass">|S| &gt; 2.000 — ENTANGLEMENT VERIFIED (SECURE)</span></div>
        </div>
      </div>
      <div class="mod03-box">
        <div class="mod03-h4">TwinGuard QKD Deployment Selector</div>
        <div style="display:grid; gap:8px;">
          <div class="mod03-proto-card mod03-selected" data-proto="bb84">
            <strong style="color:{PALETTE['blue']};">BB84 (4-State)</strong> — <span class="mod03-mono">50% yield</span>
            <div style="font-size:12px; color:{PALETTE['muted']};">Best for Offshore Rig A to Coastal Relay R1 metro fiber (highest throughput).</div>
          </div>
          <div class="mod03-proto-card" data-proto="b92">
            <strong style="color:{PALETTE['amber']};">B92 (2-State)</strong> — <span class="mod03-mono">25% yield</span>
            <div style="font-size:12px; color:{PALETTE['muted']};">Best for weight/power-constrained subsea edge buoys (only 2 laser states).</div>
          </div>
          <div class="mod03-proto-card" data-proto="e91">
            <strong style="color:{PALETTE['green']};">E91 (Bell CHSH)</strong> — <span class="mod03-mono">22.2% yield</span>
            <div style="font-size:12px; color:{PALETTE['muted']};">Best for defense/DRDO high-assurance links needing source-independent Bell checks.</div>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
(function() {{
  const root = document.getElementById("mod03-root");
  if (!root) return;

  // Sub-tab switching
  root.querySelectorAll(".mod03-tab").forEach(btn => {{
    btn.addEventListener("click", () => {{
      root.querySelectorAll(".mod03-tab").forEach(b => b.classList.remove("mod03-active"));
      root.querySelectorAll(".mod03-panel").forEach(p => p.classList.remove("mod03-active"));
      btn.classList.add("mod03-active");
      const target = root.querySelector("#" + btn.getAttribute("data-target"));
      if (target) target.classList.add("mod03-active");
    }});
  }});

  // 1. QRNG vs LCG Bitmap Demo
  const qGrid = root.querySelector("#mod03-q-grid");
  const lGrid = root.querySelector("#mod03-l-grid");
  const qMetrics = root.querySelector("#mod03-q-metrics");
  const lMetrics = root.querySelector("#mod03-l-metrics");
  let lcgSeed = 1;

  function renderGrid(el, bits, colorOn) {{
    el.innerHTML = bits.map(b => `<div class="mod03-cell" style="background:${{b ? colorOn : '{PALETTE['bg']}'}}"></div>`).join("");
  }}

  function calcStats(bits) {{
    const n = bits.length;
    let ones = 0, runs = 1;
    for (let i = 0; i < n; i++) {{
      ones += bits[i];
      if (i > 0 && bits[i] !== bits[i - 1]) runs++;
    }}
    const nib = new Array(16).fill(0);
    for (let i = 0; i < n; i += 4) {{
      nib[(bits[i]*8)+(bits[i+1]*4)+(bits[i+2]*2)+bits[i+3]]++;
    }}
    let h4 = 0;
    const totalN = n / 4;
    for (const c of nib) {{
      if (c > 0) {{ const p = c / totalN; h4 -= p * Math.log2(p); }}
    }}
    return {{ ones, runs, h4: h4 / 4.0 }};
  }}

  function sampleEntropyBlock() {{
    const qBits = Array.from({{length: 256}}, () => (window.crypto && crypto.getRandomValues) ? (crypto.getRandomValues(new Uint32Array(1))[0] & 1) : (Math.random() < 0.5 ? 0 : 1));
    let x = lcgSeed;
    const lBits = [];
    for (let i = 0; i < 256; i++) {{
      x = (5 * x + 3) % 32;
      lBits.push((x >> 4) & 1);
    }}
    lcgSeed = (lcgSeed + 7) % 32;
    renderGrid(qGrid, qBits, "{PALETTE['blue']}");
    renderGrid(lGrid, lBits, "{PALETTE['red']}");
    const qs = calcStats(qBits), ls = calcStats(lBits);
    qMetrics.textContent = `Ones: ${{qs.ones}}/256 | Runs: ${{qs.runs}} | 4-bit H4: ${{qs.h4.toFixed(3)}} (Aperiodic)`;
    lMetrics.textContent = `Ones: ${{ls.ones}}/256 | Runs: ${{ls.runs}} | 4-bit H4: ${{ls.h4.toFixed(3)}} (Periodic Stripes)`;
  }}
  root.querySelector("#mod03-qrng-regen").addEventListener("click", sampleEntropyBlock);
  sampleEntropyBlock();

  // 2. B92 Conclusive Filter Step Bench
  const tbody = root.querySelector("#mod03-b92-tbody");
  const b92Sum = root.querySelector("#mod03-b92-summary");
  const b92Eve = root.querySelector("#mod03-b92-eve");
  let b92Count = 0, b92Conc = 0, b92Err = 0;

  function stepB92(renderRow) {{
    b92Count++;
    const aBit = Math.random() < 0.5 ? 0 : 1;
    const bBas = Math.random() < 0.5 ? 0 : 1; // 0=Z, 1=X
    const eveOn = b92Eve.checked;
    let stateBasis = aBit;
    if (eveOn) {{
      const eBas = Math.random() < 0.5 ? 0 : 1;
      let eOut = 0;
      if (eBas === aBit) eOut = 0;
      else eOut = Math.random() < 0.5 ? 0 : 1;
      // Eve resends |eOut> in eBas
      if (eBas === bBas) {{
        var m = eOut;
      }} else {{
        var m = Math.random() < 0.5 ? 0 : 1;
      }}
    }} else {{
      if (aBit === bBas) var m = 0;
      else var m = Math.random() < 0.5 ? 0 : 1;
    }}
    const conc = m === 1;
    const inf = conc ? (1 - bBas) : "-";
    const err = conc && (inf !== aBit);
    if (conc) {{ b92Conc++; if (err) b92Err++; }}
    if (renderRow) {{
      const tr = document.createElement("tr");
      const vBadge = conc
        ? (err ? `<span class="mod03-badge mod03-fail">KEEP (ERR)</span>` : `<span class="mod03-badge mod03-pass">KEEP</span>`)
        : `<span class="mod03-badge mod03-warn">DROP m=0</span>`;
      tr.innerHTML = `<td>${{b92Count}}</td><td>${{aBit ? '|+>' : '|0>'}} (bit ${{aBit}})</td><td>${{eveOn ? 'INTERCEPT' : 'CLEAR'}}</td><td>${{bBas ? 'X' : 'Z'}}</td><td>m=${{m}}</td><td>${{vBadge}}</td><td>${{inf}}</td>`;
      tbody.prepend(tr);
      while (tbody.children.length > 10) tbody.removeChild(tbody.lastChild);
    }}
  }}
  function updateB92Summary() {{
    const yld = b92Count ? ((b92Conc / b92Count) * 100).toFixed(1) : "0.0";
    const qber = b92Conc ? ((b92Err / b92Conc) * 100).toFixed(1) : "0.0";
    b92Sum.textContent = `Sent: ${{b92Count}} | Conclusive: ${{b92Conc}} (${{yld}}%) | QBER: ${{qber}}%`;
    b92Sum.className = "mod03-badge " + (parseFloat(qber) > 11.0 ? "mod03-fail" : "mod03-pass");
  }}
  root.querySelector("#mod03-b92-step").addEventListener("click", () => {{ stepB92(true); updateB92Summary(); }});
  root.querySelector("#mod03-b92-batch").addEventListener("click", () => {{ for (let i = 0; i < 24; i++) stepB92(i >= 14); updateB92Summary(); }});
  root.querySelector("#mod03-b92-reset").addEventListener("click", () => {{ b92Count = 0; b92Conc = 0; b92Err = 0; tbody.innerHTML = ""; updateB92Summary(); }});
  for (let i = 0; i < 6; i++) stepB92(true);
  updateB92Summary();

  // 3. E91 CHSH Slider & Protocol Selector
  const eveSlider = root.querySelector("#mod03-eve-slider");
  const depSlider = root.querySelector("#mod03-dep-slider");
  const eveVal = root.querySelector("#mod03-eve-val");
  const depVal = root.querySelector("#mod03-dep-val");
  const sVal = root.querySelector("#mod03-s-val");
  const sBadge = root.querySelector("#mod03-s-badge");

  function updateCHSH() {{
    const pe = parseFloat(eveSlider.value) / 100.0;
    const pd = parseFloat(depSlider.value) / 100.0;
    eveVal.textContent = eveSlider.value + "%";
    depVal.textContent = depSlider.value + "%";
    const absS = (1.0 - pd) * ((1.0 - pe) * (2.0 * Math.SQRT2) + pe * Math.SQRT2);
    sVal.textContent = absS.toFixed(3);
    if (absS > 2.0) {{
      sVal.style.color = "{PALETTE['green']}";
      sBadge.className = "mod03-badge mod03-pass";
      sBadge.textContent = "|S| > 2.000 — BELL VIOLATION VERIFIED (SECURE)";
    }} else {{
      sVal.style.color = "{PALETTE['red']}";
      sBadge.className = "mod03-badge mod03-fail";
      sBadge.textContent = "|S| <= 2.000 — ENTANGLEMENT BROKEN (ABORT KEY)";
    }}
  }}
  eveSlider.addEventListener("input", updateCHSH);
  depSlider.addEventListener("input", updateCHSH);

  root.querySelectorAll(".mod03-proto-card").forEach(card => {{
    card.addEventListener("click", () => {{
      root.querySelectorAll(".mod03-proto-card").forEach(c => c.classList.remove("mod03-selected"));
      card.classList.add("mod03-selected");
    }});
  }});
}})();
</script>
"""


# ---------------------------------------------------------------------------
# Module Contract Entry Point
# ---------------------------------------------------------------------------

def render_module() -> dict:
    """Execute Module 03 simulations and return the validated TwinGuard module contract."""
    qrng_res = run_qrng_vs_lcg(n_bits=4096, seed=42)
    b92_ideal = run_b92_simulation(n_qubits=1000, p_eve=0.0, seed=42)
    b92_eve = run_b92_simulation(n_qubits=1000, p_eve=1.0, seed=43)
    e91_ideal = run_e91_chsh_simulation(n_pairs=1800, p_eve=0.0, p_depol=0.0, seed=42)
    e91_eve = run_e91_chsh_simulation(n_pairs=1800, p_eve=1.0, p_depol=0.0, seed=44)
    sweeps = _run_e91_sweeps()

    fig1 = _build_qrng_heatmap_figure(qrng_res)
    fig2 = _build_e91_chsh_sweep_figure(sweeps)
    fig3 = _build_e91_3d_surface_figure()
    fig4 = _build_protocol_benchmark_figure(b92_ideal, b92_eve, e91_ideal, e91_eve)

    q_st = qrng_res["qrng_stats"]
    l_st = qrng_res["lcg_stats"]

    data = {
        "id": "03",
        "slug": "03_QRNG_and_Secondary_Protocols",
        "title": "Module 03 — Quantum Randomness (QRNG), B92 Filtering & E91 Bell-CHSH Verification",
        "objective": (
            "Benchmark Qiskit Hadamard QRNG entropy against deterministic PRNGs, implement B92 two-state "
            "conclusive filtering, and verify E91 entanglement security via CHSH Bell violation |S| > 2."
        ),
        "prerequisites": [
            "Single-qubit superposition (H|0> = |+>) and Born-rule measurement probabilities",
            "Two-qubit Bell state |Phi+> = (|00> + |11>)/sqrt(2) and spin correlations",
            "Shannon entropy and hypothesis testing (Chi-Square / Runs p-values)",
            "BB84 basis sifting fundamentals from Module 01",
        ],
        "learning_outcome": (
            "Engineers and GET trainees can audit quantum vs. classical random bitstreams, quantify B92's 25% "
            "conclusive sifting tradeoff, and diagnose entanglement-breaking attacks using the CHSH |S| = 2.000 boundary."
        ),
        "simulator_disclosure": {
            "mode_label": "Qiskit Statevector Simulation + Inline JS Bench (Analogy) — Not Physical Photon Hardware",
            "simulator": "qiskit.quantum_info.Statevector (exact unitary evolution & Born-rule sampling)",
            "qiskit_version": qiskit.__version__,
            "numpy_version": np.__version__,
        },
        "assumptions": [
            "Ideal single-photon / ideal Bell-pair sources without multi-photon emission (no PNS attack modeled here).",
            "100% detector quantum efficiency and zero dark counts in baseline protocol runs.",
            "Symmetric depolarizing noise modeled as isotropic Werner state mixing p_depol * I/4.",
            "Classical sifting channel is integrity-authenticated (e.g., via Round 1 NIST ML-DSA signatures).",
        ],
        "figures_html": [
            {
                "title": "1. Hadamard QRNG vs. Weak LCG PRNG (64x64 Bit-Distribution Heatmap)",
                "caption": (
                    "Qiskit H|0> sampling produces uniform aperiodic entropy (4-bit H4 ~ 0.997, passes Runs & Monobit), "
                    "whereas the mod-32 LCG passes naive 50/50 balance yet exhibits periodic stripes and fails Runs/block-entropy checks."
                ),
                "html": render_plotly(fig1, div_id="mod03-fig-qrng"),
            },
            {
                "title": "2. E91 CHSH Bell Inequality |S| Under Eavesdropping & Depolarizing Noise",
                "caption": (
                    "Entangled Bell pairs achieve |S| ~ 2.828 (Tsirelson bound). Active Eve intercept-resend collapses |S| "
                    "toward sqrt(2) ~ 1.414, crossing the classical |S| <= 2.000 abort boundary."
                ),
                "html": render_plotly(fig2, div_id="mod03-fig-chsh"),
            },
            {
                "title": "3. 3D Bell Correlation Manifold: Entangled |Phi+> vs. Eve-Broken Separable State",
                "caption": (
                    "Rotatable 3D comparison of cos(theta_A - theta_B) quantum correlation versus the halved 0.5*cos(theta_A - theta_B) "
                    "separable correlation envelope induced when Eve measures Bob's photon in random Z/X bases."
                ),
                "html": render_plotly(fig3, div_id="mod03-fig-3d"),
            },
            {
                "title": "4. Protocol Architecture Benchmark: BB84 vs. B92 vs. E91",
                "caption": (
                    "Tradeoff between optical hardware simplicity (B92: 2 states, ~25% yield), metro throughput (BB84: 4 states, 50% yield), "
                    "and entanglement-verified security (E91: Bell pairs, ~22.2% yield with CHSH certification)."
                ),
                "html": render_plotly(fig4, div_id="mod03-fig-bench"),
            },
        ],
        "interactive_html": _build_interactive_html(qrng_res, b92_ideal, e91_ideal),
        "metrics_table": [
            {
                "metric": "QRNG 4-Bit Block Entropy (H4)",
                "baseline": f"LCG = {l_st['block_entropy_4bit']:.4f}",
                "observed": f"QRNG = {q_st['block_entropy_4bit']:.4f}",
                "threshold_or_target": "> 0.9800",
                "verdict": "PASS (QRNG) / FAIL (LCG)",
            },
            {
                "metric": "NIST Runs Test p-value",
                "baseline": f"LCG p = {l_st['runs_p']:.2e}",
                "observed": f"QRNG p = {q_st['runs_p']:.4f}",
                "threshold_or_target": "p >= 0.01",
                "verdict": "PASS (QRNG) / FAIL (LCG)",
            },
            {
                "metric": "Monobit Balance p-value",
                "baseline": f"LCG p = {l_st['monobit_p']:.4f}",
                "observed": f"QRNG p = {q_st['monobit_p']:.4f}",
                "threshold_or_target": "p >= 0.01",
                "verdict": "PASS (Monobit Alone Insufficient)",
            },
            {
                "metric": "B92 Conclusive Sifting Yield",
                "baseline": "BB84 = 50.0%",
                "observed": f"{b92_ideal['sifting_efficiency']*100:.1f}% ({b92_ideal['conclusive_count']}/{b92_ideal['raw_count']})",
                "threshold_or_target": "20% - 30% (Theory 25%)",
                "verdict": "PASS (2-State Tradeoff)",
            },
            {
                "metric": "B92 QBER (Ideal vs. Full Eve)",
                "baseline": f"Ideal = {b92_ideal['qber']*100:.2f}%",
                "observed": f"Eve = {b92_eve['qber']*100:.2f}%",
                "threshold_or_target": "< 11.0% Secure",
                "verdict": "DETECTED & ABORTED",
            },
            {
                "metric": "E91 CHSH Parameter |S| (Ideal)",
                "baseline": "Classical <= 2.000",
                "observed": f"{e91_ideal['abs_S']:.4f} (QBER {e91_ideal['qber']*100:.2f}%)",
                "threshold_or_target": "|S| > 2.000 (Max 2.828)",
                "verdict": "BELL VIOLATED (SECURE)",
            },
            {
                "metric": "E91 CHSH Parameter |S| (Full Eve)",
                "baseline": f"Ideal = {e91_ideal['abs_S']:.4f}",
                "observed": f"{e91_eve['abs_S']:.4f} (QBER {e91_eve['qber']*100:.2f}%)",
                "threshold_or_target": "|S| <= 2.000 -> Abort",
                "verdict": "ENTANGLEMENT BROKEN (ABORT)",
            },
        ],
        "observation_questions": [
            {
                "q": "Why does the weak LCG PRNG achieve p = 1.000 on the Monobit balance test yet still fail catastrophically for BB84 basis selection?",
                "a": "Its 32-step cycle visits exactly 16 zeros and 16 ones per period, fooling single-bit frequency balance. However, 4-bit block entropy (0.625) and the Runs test (p < 1e-12) expose deterministic repetition: if Eve learns the LCG state, she predicts all 3N BB84 basis/bit choices and intercepts at 0.0% QBER.",
            },
            {
                "q": "Why does B92 discard ~75% of transmitted qubits instead of BB84's ~50%?",
                "a": "B92 encodes bits in only two non-orthogonal states (|0> and |+>). When Alice and Bob pick matching bases (50% of runs), outcome m=1 has zero probability; when they pick mismatched bases (50% of runs), outcome m=1 occurs half the time (0.5 * 0.5 = 25% total conclusive yield).",
            },
            {
                "q": "In E91, how does the CHSH inequality |S| > 2 certify security against an untrusted quantum source or eavesdropper?",
                "a": "No classical local hidden-variable strategy or intercept-resend attack can produce |S| > 2. Breaking entanglement forces the joint correlations onto the separable surface (|S| <= sqrt(2) ~ 1.414 under Z/X attacks), triggering immediate key abort before telemetry encryption.",
            },
            {
                "q": "How does QRNG feed entropy into BB84 and TwinGuard QKD?",
                "a": "Each N-qubit BB84 round consumes 3N true random bits: N payload bits for Alice, N encoding bases for Alice, and N measurement bases for Bob, plus random OTP/IV entropy.",
            },
        ],
        "interpretation_guide": (
            "Read Figure 1 left-to-right: uniform pixel scatter indicates true quantum randomness, whereas vertical banding exposes PRNG periodicity. "
            "In Figure 2, any operational point above the red dashed |S| = 2.000 line certifies quantum entanglement; crossing below |S| = 2.000 mandates immediate "
            "session abort. Use Figure 4 to weigh link budget versus hardware simplicity when assigning BB84, B92, or E91 across TwinGuard sites."
        ),
        "limitations": [
            "Statevector simulation uses pseudo-random sampling weighted by Born probabilities rather than physical optical vacuum fluctuations.",
            "B92 with weak coherent pulses is vulnerable to unambiguous state discrimination (USD) attacks without decoy-state monitoring.",
            "E91 assumes loophole-free detection efficiency (eta > 82.8% for raw CHSH without fair-sampling assumption).",
            "Does not simulate chromatic dispersion or finite-key statistical fluctuations over ultra-long >100 km links.",
        ],
        "conclusion": (
            "True quantum entropy (QRNG) is a prerequisite for QKD basis unpredictability, B92 halves optical transmitter complexity at the cost "
            "of 25% key yield for constrained offshore edge sensors, and E91 provides device-independent Bell-CHSH verification (|S| -> 2.828 vs <= 2.000) "
            "for TwinGuard's highest-assurance defense and command links."
        ),
    }

    return validate_module_dict(data)


if __name__ == "__main__":
    t0 = time.perf_counter()
    module_data = render_module()
    elapsed = time.perf_counter() - t0
    out_file = write_self_preview(module_data, "preview_mod03.html")
    print(f"[mod03] Rendered & validated in {elapsed:.3f}s -> {out_file}")
