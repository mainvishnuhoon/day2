"""Pytest suite for Module 03 (QRNG, B92, E91 CHSH)."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.module_contract import validate_module_dict
from src.modules.mod03_qrng_b92_e91 import (
    render_module,
    run_b92_simulation,
    run_e91_chsh_simulation,
    run_qrng_vs_lcg,
)


def test_render_module_contract_and_performance():
    t0 = time.perf_counter()
    data = render_module()
    elapsed = time.perf_counter() - t0

    validate_module_dict(data)
    assert data["id"] == "03"
    assert data["slug"] == "03_QRNG_and_Secondary_Protocols"
    assert elapsed < 1.5, f"render_module() too slow: {elapsed:.3f}s"
    assert len(data["observation_questions"]) >= 3


def test_qrng_passes_statistical_suite_and_lcg_fails():
    res = run_qrng_vs_lcg(n_bits=4096, seed=42)
    q = res["qrng_stats"]
    l = res["lcg_stats"]

    assert q["monobit_p"] > 0.01
    assert q["runs_p"] > 0.01
    assert q["block_entropy_4bit"] > 0.98

    assert l["runs_p"] < 0.01
    assert l["block_entropy_4bit"] < 0.85


def test_b92_conclusive_filtering_and_eve_detection():
    ideal = run_b92_simulation(n_qubits=1000, p_eve=0.0, seed=42)
    assert 0.20 <= ideal["sifting_efficiency"] <= 0.30
    assert ideal["qber"] == 0.0

    eve = run_b92_simulation(n_qubits=1000, p_eve=1.0, seed=43)
    assert eve["qber"] > 0.10


def test_e91_chsh_violation_and_eve_collapse():
    ideal = run_e91_chsh_simulation(n_pairs=1800, p_eve=0.0, p_depol=0.0, seed=42)
    assert ideal["abs_S"] > 2.65
    assert ideal["bell_violated"] is True
    assert ideal["qber"] == 0.0

    eve = run_e91_chsh_simulation(n_pairs=1800, p_eve=1.0, p_depol=0.0, seed=44)
    assert eve["abs_S"] <= 2.0
    assert eve["bell_violated"] is False


def test_html_hygiene_and_scoping():
    data = render_module()
    assert len(data["figures_html"]) == 4
    for fig in data["figures_html"]:
        html = fig["html"]
        assert "plotly-latest" not in html
        assert len(html) < 500_000  # Confirm include_plotlyjs=False (no ~4.8MB bundle)

    interactive = data["interactive_html"]
    assert "mod03-" in interactive
    assert "(function()" in interactive
