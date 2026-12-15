"""Verification suite for Module 04: Trusted-Node QKD Relay & Telemetry."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.module_contract import validate_module_dict
from src.modules.mod04_trusted_node_app import (
    DEFAULT_TELEMETRY,
    SHOR_PRESKILL_QBER_LIMIT,
    TARGET_SIFTED_BITS,
    encrypt_otp_telemetry,
    render_module,
    simulate_bb84_hop,
    xor_keys,
)


def test_module04_contract_and_runtime() -> None:
    t0 = time.perf_counter()
    data = render_module()
    elapsed = time.perf_counter() - t0

    validated = validate_module_dict(data)
    assert validated["id"] == "04"
    assert validated["slug"] == "04_Secure_Communication_Demo"
    assert elapsed < 1.5, f"render_module() took {elapsed:.3f}s (expected < 1.5s)"
    assert len(validated["figures_html"]) == 2
    assert len(validated["metrics_table"]) >= 5
    assert len(validated["observation_questions"]) >= 3


def test_trusted_relay_xor_forwarding_and_otp_roundtrip() -> None:
    hop1 = simulate_bb84_hop(n_target_sifted=TARGET_SIFTED_BITS, distance_km=65.0, p_eve=0.0, seed=42)
    hop2 = simulate_bb84_hop(n_target_sifted=TARGET_SIFTED_BITS, distance_km=45.0, p_eve=0.0, seed=1042)

    k1 = hop1["alice_key"]
    k2 = hop2["alice_key"]
    assert len(k1) == 336
    assert len(k2) == 336

    p_relay = xor_keys(k1, k2)
    assert np.array_equal(xor_keys(k1, p_relay), k2)
    k_e2e = xor_keys(p_relay, k2)
    assert np.array_equal(k_e2e, k1)

    payload = "RIG-OH2 | PRESSURE:94.2BAR | ZONE-3 CLEAR"
    assert payload == DEFAULT_TELEMETRY
    assert len(payload.encode("utf-8")) == 41

    otp = encrypt_otp_telemetry(payload, k_e2e)
    assert otp["n_bytes"] == 41
    assert otp["n_bits"] == 328
    assert otp["lossless"] is True
    assert otp["decrypted_text"] == payload


def test_eve_attack_triggers_shor_preskill_abort() -> None:
    hop1_eve = simulate_bb84_hop(
        n_target_sifted=TARGET_SIFTED_BITS,
        distance_km=65.0,
        p_eve=1.0,
        channel_noise=0.015,
        seed=2042,
    )
    assert hop1_eve["qber"] > SHOR_PRESKILL_QBER_LIMIT
    assert hop1_eve["qber"] > 0.20
    assert hop1_eve["abort"] is True
    assert hop1_eve["secret_fraction"] == 0.0
    assert hop1_eve["effective_bps"] == 0.0


def test_interactive_console_elements_present() -> None:
    data = render_module()
    ui = data["interactive_html"]
    assert "mod04-console" in ui
    assert "mod04-eve-toggle" in ui
    assert "mod04-insider-toggle" in ui
    assert "[Attack Fiber Hop 1 (Eve Intercept)]" in ui
    assert "[Compromise Trusted Relay R1 (Insider Memory Read)]" in ui
    assert "[ML-DSA PQC Authenticated Sifting Channel]" in ui
    assert DEFAULT_TELEMETRY in ui
