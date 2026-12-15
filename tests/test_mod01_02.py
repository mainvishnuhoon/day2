"""Tests for TwinGuard QKD Module 01 (BB84) and Module 02 (QBER & Eve)."""

from __future__ import annotations

import inspect
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.module_contract import REQUIRED_KEYS, validate_module_dict
from src.modules import mod01_bb84, mod02_qber_eve
from src.modules.mod01_bb84 import render_module as render_mod01
from src.modules.mod01_bb84 import run_bb84_simulation
from src.modules.mod02_qber_eve import (
    binary_entropy,
    render_module as render_mod02,
    run_monte_carlo_qber_sweep,
    shor_preskill_rate,
)


def test_mod01_contract_and_speed() -> None:
    t0 = time.perf_counter()
    mod = render_mod01()
    elapsed = time.perf_counter() - t0

    assert validate_module_dict(mod) is True
    assert all(k in mod for k in REQUIRED_KEYS)
    assert mod["id"] == "01"
    assert mod["slug"] == "01_BB84_Simulation"
    assert len(mod["figures_html"]) == 2
    assert elapsed < 1.5, f"mod01 render_module took {elapsed:.3f}s (limit 1.5s)"


def test_mod02_contract_and_speed() -> None:
    t0 = time.perf_counter()
    mod = render_mod02()
    elapsed = time.perf_counter() - t0

    assert validate_module_dict(mod) is True
    assert all(k in mod for k in REQUIRED_KEYS)
    assert mod["id"] == "02"
    assert mod["slug"] == "02_Eavesdropping_and_QBER"
    assert len(mod["figures_html"]) == 3
    assert elapsed < 1.5, f"mod02 render_module took {elapsed:.3f}s (limit 1.5s)"


def test_ideal_bb84_zero_qber_and_sifting_efficiency() -> None:
    res = run_bb84_simulation(n_qubits=256, p_eve=0.0, p_noise=0.0, seed=42)
    assert res["raw_count"] == 256
    assert res["qber"] == 0.0
    assert res["error_count"] == 0
    assert 0.40 <= res["sifting_efficiency"] <= 0.60
    assert len(res["sample_trace"]) == 24


def test_full_eve_bb84_monte_carlo_qber() -> None:
    qbers = [
        run_bb84_simulation(n_qubits=300, p_eve=1.0, p_noise=0.0, seed=1000 + i)["qber"]
        for i in range(35)
    ]
    mean_q = float(np.mean(qbers))
    std_q = float(np.std(qbers, ddof=1))
    assert 0.21 <= mean_q <= 0.29
    assert std_q > 0.0


def test_shor_preskill_rates() -> None:
    assert shor_preskill_rate(0.0) == 1.0
    assert shor_preskill_rate(0.05) > 0.4
    assert shor_preskill_rate(0.115) == 0.0
    assert 0.0 <= binary_entropy(0.5) <= 1.0


def test_monte_carlo_sweep_structure_and_attribution() -> None:
    sweep = run_monte_carlo_qber_sweep(n_qubits=300, trials=35, seed=101)
    assert len(sweep["sweep_a_pure_noise"]) == 8
    assert len(sweep["sweep_b_pure_eve"]) == 8
    assert len(sweep["sweep_b_offshore_eve"]) == 8

    # Calibrated offshore fiber (~2% noise) vs full Eve burst (~25%+)
    cal = sweep["calibrated_offshore"]
    assert 0.005 <= cal["mean_qber"] <= 0.04
    assert sweep["sweep_b_offshore_eve"][-1]["z_score"] > 3.0
    assert sweep["sweep_b_offshore_eve"][-1]["attribution"] == "ACTIVE EAVESDROPPING BURST"


def test_qiskit_safe_api_and_ui_guardrails() -> None:
    mod01_src = inspect.getsource(mod01_bb84)
    mod02_src = inspect.getsource(mod02_qber_eve)

    for forbidden in ("qiskit_aer", "Aer", "execute(", ".measure(", "FigureWidget"):
        assert forbidden not in mod01_src, f"Forbidden token '{forbidden}' found in mod01_bb84.py"
        assert forbidden not in mod02_src, f"Forbidden token '{forbidden}' found in mod02_qber_eve.py"
