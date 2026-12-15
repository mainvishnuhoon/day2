# TwinGuard QKD — Technical Defense & Architecture Report

> **Auto-Generated:** 2026-12-15 08:25 UTC · **Event:** VIT Chennai Quantum-Learn-A-Thon Round 2 Finals · **Discovered Modules:** 4

---

## 1. Executive Problem Statement & Intrino TwinGuard Business Case

Industrial offshore assets streaming high-frequency spatial digital twin telemetry (LiDAR point clouds, structural vibration twins, subsea valve states, and SCADA actuation frames) from **Offshore Rig A** through **Coastal Relay R1** to **Chennai Command Center B** face an acute **Harvest-Now, Decrypt-Later (HNDL)** threat. Classical key exchanges (RSA/ECDH) captured today over subsea fiber or coastal optical relays can be decrypted once cryptanalytically relevant quantum computers mature, exposing critical plant topology and control commands.

**TwinGuard QKD** pairs **quantum-layer key distribution** (detecting physical photon interception via non-orthogonal state disturbance and Bell inequality violation) with **Round 1 NIST ML-DSA post-quantum classical authentication** (preventing classical channel Man-in-the-Middle impersonation during basis sifting and error reconciliation).

Alongside operational telemetry protection, TwinGuard embeds a **Corporate GET (Graduate Engineer Trainee) Upskilling Lab** so incoming OT/cybersecurity engineers build hands-on intuition for QBER thresholds, Shor–Preskill 11% abort guards, noise-vs-eavesdropping separation, and protocol trade-offs (`BB84` vs `B92` vs `E91`).

---

## 2. Simulator & Version Disclosure Matrix

| Scope | Mode Label | Backend / Runtime | Qiskit | NumPy | Plotly |
| --- | --- | --- | --- | --- | --- |
| Assembler Baseline | Runtime Environment | Python 3.12.0 / pytest 9.2.0 | 2.6.3 | 2.5.2 | 7.2.0 |
| Module 01 (`01_BB84_Simulation`) | Qiskit Statevector Born-Rule Simulation + Inline JS Photon Bench — Not Physical Photon Hardware | qiskit.quantum_info.Statevector (precomputed canonical 1-qubit Born probabilities) | 2.6.3 | 2.5.2 | 7.2.0 |
| Module 02 (`02_Eavesdropping_and_QBER`) | Qiskit Statevector Monte Carlo Sweep (35 Trials) + Inline JS Analyzer — Not Physical Photon Hardware | qiskit.quantum_info.Statevector via mod01_bb84.run_bb84_simulation | 2.6.3 | 2.5.2 | 7.2.0 |
| Module 03 (`03_QRNG_and_Secondary_Protocols`) | Qiskit Statevector Simulation + Inline JS Bench (Analogy) — Not Physical Photon Hardware | qiskit.quantum_info.Statevector (exact unitary evolution & Born-rule sampling) | 2.6.3 | 2.5.2 | 7.2.0 |
| Module 04 (`04_Secure_Communication_Demo`) | Exact Qiskit Statevector Physics + Classical Trusted-Relay & OTP Emulation | qiskit.quantum_info.Statevector (seeded np.random.default_rng, no qiskit-aer) | 2.6.3 | 2.5.2 | 7.2.0 |

---

## 3. Vertical-Slice Lab Modules (`01`..`04`)

### Module 01: Module 01 — BB84 Quantum State Preparation, Sifting & Intercept-Resend (`01_BB84_Simulation`)

- **Disclosure:** Qiskit Statevector Born-Rule Simulation + Inline JS Photon Bench — Not Physical Photon Hardware — `qiskit.quantum_info.Statevector (precomputed canonical 1-qubit Born probabilities)` (Qiskit `2.6.3`, NumPy `2.5.2`)
- **Objective:** Simulate Alice's random bit/basis encoding into rectilinear (+) and diagonal (×) single-photon states via Qiskit Statevector Born-rule sampling, followed by optional Eve intercept-resend attacks and Bob's classical basis sifting.
- **Prerequisites:** Single-qubit states |0⟩, |1⟩ (rectilinear +) and |+⟩, |-⟩ (diagonal ×); Born measurement rule P(m | ψ) = |⟨m | ψ⟩|²; Quantum no-cloning theorem and conjugate-basis disturbance
- **Expected Learning Outcome:** Engineers and GET trainees can trace single-photon BB84 preparation, explain why basis sifting retains ~50% of raw transmissions, and observe how active intercept-resend injects a ~25% QBER signature.

#### Quantitative Verification Metrics

| Metric | Baseline | Observed | Threshold / Target | Verdict |
| --- | --- | --- | --- | --- |
| Ideal BB84 Sifting Efficiency (p_eve=0.0) | Theory = 50.0% | 47.7% (122/256) | 40.0% - 60.0% | **NOMINAL (PASS)** |
| Ideal BB84 QBER (p_eve=0.0, p_noise=0.0) | Theory = 0.00% | 0.00% (122 usable) | <= 11.0% Safe | **SAFE (KEY ACCEPTED)** |
| Partial Eve Intercept-Resend QBER (p_eve=0.5) | Theory ~ 12.50% | 13.74% (113 usable) | <= 11.0% Safe | **ABORT (> 11.0%)** |
| Full Eve Intercept-Resend QBER (p_eve=1.0) | Theory ~ 25.00% | 21.68% (112 usable) | > 11.0% -> Abort | **ABORT (EVE DETECTED)** |

#### Simulation Assumptions

- Ideal single-photon BB84 source (no multi-photon photon-number-splitting side-channel modeled).
- Uniformly random, independent basis choices for Alice, Bob, and Eve.
- Lossless detector efficiency normalized over detected sifted photons; channel noise modeled as symmetric bit-flip p_noise.

#### Interpretation Guide

Inspect Figure 1 top-to-bottom: matching Alice/Bob bases survive sifting while mismatches are discarded. Red ERR cells appear only inside matching-basis positions where Eve measured in the conjugate basis. Use the interactive bench above to step photon-by-photon and watch the live QBER badge switch from SAFE to ABORT.

#### GET Observation Questions & Answers

1. **Q:** Why does BB84 retain roughly 50% of transmitted photons after classical basis sifting?
   **A:** Alice and Bob independently pick between two conjugate bases (+ and ×) with equal probability 0.5, so their bases match half the time.
2. **Q:** Why does a full intercept-resend attack (p_eve = 1.0) produce an expected QBER of 25%?
   **A:** Eve picks the wrong basis 50% of the time, collapsing the photon into a conjugate eigenstate. When Bob later measures in Alice's original basis, he gets a random bit flipped with probability 50%, giving 0.5 × 0.5 = 0.25.
3. **Q:** Can Eve hide her presence by only tapping a small fraction of photons in an offshore link?
   **A:** Even partial tapping increases QBER by ΔQ ≈ 0.25·p_eve. Above the 11.0% Shor-Preskill cutoff, no secret key can be distilled and the session aborts.

#### Hardware & Model Limitations

- Models discrete single-qubit prepare-and-measure rounds rather than decoy-state weak coherent pulses.
- Classical authenticated channel for basis sifting is assumed integrity-protected out-of-band.
- Does not simulate detector dead-time or dark-count timing jitter.

#### Conclusion

Qiskit Statevector BB84 confirms 0.00% QBER under ideal fiber (122 sifted bits) and 21.68% QBER under full intercept-resend, giving TwinGuard QKD an unambiguous quantum physical-layer tamper alarm.

---

### Module 02: Module 02 — Eavesdropping Detection, Shor-Preskill Bound & Monte Carlo QBER (`02_Eavesdropping_and_QBER`)

- **Disclosure:** Qiskit Statevector Monte Carlo Sweep (35 Trials) + Inline JS Analyzer — Not Physical Photon Hardware — `qiskit.quantum_info.Statevector via mod01_bb84.run_bb84_simulation` (Qiskit `2.6.3`, NumPy `2.5.2`)
- **Objective:** Quantify Monte Carlo QBER statistics across channel bit-flip noise and Eve intercept-resend rates, derive the Shor-Preskill secret key rate r(Q), and separate stationary offshore fiber noise from active eavesdropping bursts.
- **Prerequisites:** BB84 sifting and QBER definition from Module 01; Binary Shannon entropy h(Q) = -Q log₂ Q - (1 - Q) log₂(1 - Q); Standard score (Z-score) anomaly detection over rolling telemetry windows
- **Expected Learning Outcome:** Engineers and GET trainees can calculate secret key distillation rate r(Q), explain why key rate collapses to zero at 11.0% QBER, and separate environmental splice drift from active fiber tapping.

#### Quantitative Verification Metrics

| Metric | Baseline | Observed | Threshold / Target | Verdict |
| --- | --- | --- | --- | --- |
| Ideal Quantum Fiber (p_noise=0%, p_eve=0%) | Z = +0.0σ vs Offshore Cal | QBER 0.00% ± 0.00% | <= 11.0% | r(Q)=1.000 | **NOMINAL (PASS)** |
| Calibrated Offshore Fiber (p_noise=2%, p_eve=0%) | Z = +0.0σ vs Offshore Cal | QBER 1.83% ± 1.04% | <= 11.0% | r(Q)=0.736 | **SAFE — STATIONARY NOISE** |
| Degraded Splice Noise (p_noise=8%, p_eve=0%) | Z = +5.5σ vs Offshore Cal | QBER 7.58% ± 2.46% | <= 11.0% | r(Q)=0.226 | **WARN — HIGH ATTENUATION** |
| Offshore + Partial Eve (p_noise=2%, p_eve=40%) | Z = +9.9σ vs Offshore Cal | QBER 12.15% ± 2.85% | <= 11.0% | r(Q)=0.000 | **ABORT — EVE BURST** |
| Full Eve Intercept-Resend (p_noise=0%, p_eve=100%) | Z = +22.4σ vs Offshore Cal | QBER 25.04% ± 3.01% | <= 11.0% | r(Q)=0.000 | **ABORT — EVE BURST** |

#### Simulation Assumptions

- Shor-Preskill asymptotic one-way post-processing rate r(Q) = max(0, 1 - 2·h(Q)) without finite-key penalty.
- Independent bit-flip channel noise p_noise applied after Eve's intercept-resend interaction.
- 300 raw qubits per Monte Carlo trial (~150 sifted bits) yielding binomial sampling σ ≈ sqrt(Q(1-Q)/N_sifted).

#### Interpretation Guide

In Figure 1, curves inside the green shaded band (QBER <= 11%) support positive key distillation; entering the red band forces immediate abort. Figure 2 shows exact key-rate collapse at 11.0%, and Figure 3 maps the joint (p_eve, p_noise) safety manifold.

#### GET Observation Questions & Answers

1. **Q:** Why does the Shor-Preskill secret key rate r(Q) = 1 - 2·h(Q) reach zero near 11.0% QBER?
   **A:** At Q ≈ 0.110, binary entropy h(Q) ≈ 0.500, so error-correction leakage plus privacy-amplification compression consumes 100% of the sifted key.
2. **Q:** How does TwinGuard distinguish calibrated offshore fiber noise (~2% QBER) from an active Eve tap?
   **A:** Stationary subsea fiber noise stays near 2.0% ± 0.8% (|Z| < 2.5), whereas an active tap injects ΔQ ≈ +0.25·p_eve and triggers a sharp Z-score spike (Z > 3.0) across consecutive windows.
3. **Q:** What happens when 2% offshore fiber noise combines with a 40% partial intercept-resend attack?
   **A:** Expected QBER rises to ~11.8%, crossing the 11.0% abort boundary even though neither source alone looks extreme at first glance.

#### Hardware & Model Limitations

- Asymptotic Shor-Preskill bound does not include finite-size statistical confidence penalties.
- Symmetric bit-flip noise model omits bursty polarization-mode dispersion spikes.
- Assumes independent identically distributed photon errors within each 300-qubit window.

#### Conclusion

Calibrated offshore fiber (1.83% ± 1.04% QBER) operates safely with r(Q) = 0.736, while active intercept-resend attacks trigger immediate Z-score attribution and Shor-Preskill session abort above 11.0% QBER.

---

### Module 03: Module 03 — Quantum Randomness (QRNG), B92 Filtering & E91 Bell-CHSH Verification (`03_QRNG_and_Secondary_Protocols`)

- **Disclosure:** Qiskit Statevector Simulation + Inline JS Bench (Analogy) — Not Physical Photon Hardware — `qiskit.quantum_info.Statevector (exact unitary evolution & Born-rule sampling)` (Qiskit `2.6.3`, NumPy `2.5.2`)
- **Objective:** Benchmark Qiskit Hadamard QRNG entropy against deterministic PRNGs, implement B92 two-state conclusive filtering, and verify E91 entanglement security via CHSH Bell violation |S| > 2.
- **Prerequisites:** Single-qubit superposition (H|0> = |+>) and Born-rule measurement probabilities; Two-qubit Bell state |Phi+> = (|00> + |11>)/sqrt(2) and spin correlations; Shannon entropy and hypothesis testing (Chi-Square / Runs p-values); BB84 basis sifting fundamentals from Module 01
- **Expected Learning Outcome:** Engineers and GET trainees can audit quantum vs. classical random bitstreams, quantify B92's 25% conclusive sifting tradeoff, and diagnose entanglement-breaking attacks using the CHSH |S| = 2.000 boundary.

#### Quantitative Verification Metrics

| Metric | Baseline | Observed | Threshold / Target | Verdict |
| --- | --- | --- | --- | --- |
| QRNG 4-Bit Block Entropy (H4) | LCG = 0.6250 | QRNG = 0.9969 | > 0.9800 | **PASS (QRNG) / FAIL (LCG)** |
| NIST Runs Test p-value | LCG p = 1.60e-15 | QRNG p = 0.9419 | p >= 0.01 | **PASS (QRNG) / FAIL (LCG)** |
| Monobit Balance p-value | LCG p = 1.0000 | QRNG p = 0.4165 | p >= 0.01 | **PASS (Monobit Alone Insufficient)** |
| B92 Conclusive Sifting Yield | BB84 = 50.0% | 25.4% (254/1000) | 20% - 30% (Theory 25%) | **PASS (2-State Tradeoff)** |
| B92 QBER (Ideal vs. Full Eve) | Ideal = 0.00% | Eve = 30.10% | < 11.0% Secure | **DETECTED & ABORTED** |
| E91 CHSH Parameter |S| (Ideal) | Classical <= 2.000 | 2.8700 (QBER 0.00%) | |S| > 2.000 (Max 2.828) | **BELL VIOLATED (SECURE)** |
| E91 CHSH Parameter |S| (Full Eve) | Ideal = 2.8700 | 1.4100 (QBER 24.25%) | |S| <= 2.000 -> Abort | **ENTANGLEMENT BROKEN (ABORT)** |

#### Simulation Assumptions

- Ideal single-photon / ideal Bell-pair sources without multi-photon emission (no PNS attack modeled here).
- 100% detector quantum efficiency and zero dark counts in baseline protocol runs.
- Symmetric depolarizing noise modeled as isotropic Werner state mixing p_depol * I/4.
- Classical sifting channel is integrity-authenticated (e.g., via Round 1 NIST ML-DSA signatures).

#### Interpretation Guide

Read Figure 1 left-to-right: uniform pixel scatter indicates true quantum randomness, whereas vertical banding exposes PRNG periodicity. In Figure 2, any operational point above the red dashed |S| = 2.000 line certifies quantum entanglement; crossing below |S| = 2.000 mandates immediate session abort. Use Figure 4 to weigh link budget versus hardware simplicity when assigning BB84, B92, or E91 across TwinGuard sites.

#### GET Observation Questions & Answers

1. **Q:** Why does the weak LCG PRNG achieve p = 1.000 on the Monobit balance test yet still fail catastrophically for BB84 basis selection?
   **A:** Its 32-step cycle visits exactly 16 zeros and 16 ones per period, fooling single-bit frequency balance. However, 4-bit block entropy (0.625) and the Runs test (p < 1e-12) expose deterministic repetition: if Eve learns the LCG state, she predicts all 3N BB84 basis/bit choices and intercepts at 0.0% QBER.
2. **Q:** Why does B92 discard ~75% of transmitted qubits instead of BB84's ~50%?
   **A:** B92 encodes bits in only two non-orthogonal states (|0> and |+>). When Alice and Bob pick matching bases (50% of runs), outcome m=1 has zero probability; when they pick mismatched bases (50% of runs), outcome m=1 occurs half the time (0.5 * 0.5 = 25% total conclusive yield).
3. **Q:** In E91, how does the CHSH inequality |S| > 2 certify security against an untrusted quantum source or eavesdropper?
   **A:** No classical local hidden-variable strategy or intercept-resend attack can produce |S| > 2. Breaking entanglement forces the joint correlations onto the separable surface (|S| <= sqrt(2) ~ 1.414 under Z/X attacks), triggering immediate key abort before telemetry encryption.
4. **Q:** How does QRNG feed entropy into BB84 and TwinGuard QKD?
   **A:** Each N-qubit BB84 round consumes 3N true random bits: N payload bits for Alice, N encoding bases for Alice, and N measurement bases for Bob, plus random OTP/IV entropy.

#### Hardware & Model Limitations

- Statevector simulation uses pseudo-random sampling weighted by Born probabilities rather than physical optical vacuum fluctuations.
- B92 with weak coherent pulses is vulnerable to unambiguous state discrimination (USD) attacks without decoy-state monitoring.
- E91 assumes loophole-free detection efficiency (eta > 82.8% for raw CHSH without fair-sampling assumption).
- Does not simulate chromatic dispersion or finite-key statistical fluctuations over ultra-long >100 km links.

#### Conclusion

True quantum entropy (QRNG) is a prerequisite for QKD basis unpredictability, B92 halves optical transmitter complexity at the cost of 25% key yield for constrained offshore edge sensors, and E91 provides device-independent Bell-CHSH verification (|S| -> 2.828 vs <= 2.000) for TwinGuard's highest-assurance defense and command links.

---

### Module 04: Trusted-Node QKD Relay & TwinGuard Telemetry Encryption (`04_Secure_Communication_Demo`)

- **Disclosure:** Exact Qiskit Statevector Physics + Classical Trusted-Relay & OTP Emulation — `qiskit.quantum_info.Statevector (seeded np.random.default_rng, no qiskit-aer)` (Qiskit `2.6.3`, NumPy `2.5.2`)
- **Objective:** Demonstrate end-to-end 3-node trusted-relay QKD key forwarding (Offshore Rig A → Coastal Relay R1 → Chennai Command B) using Qiskit Statevector BB84 hops, NIST ML-DSA authenticated XOR masking (P_relay = K1 ⊕ K2), and lossless One-Time Pad / AES-256-CTR encryption of live 41-byte spatial digital twin telemetry.
- **Prerequisites:** Module 01 BB84 sifting and Shor–Preskill 11% QBER abort rule; Bitwise XOR properties (K1 ⊕ K2 ⊕ K2 = K1) and One-Time Pad secrecy; Post-quantum classical authentication (Round 1 NIST ML-DSA / Dilithium)
- **Expected Learning Outcome:** Engineers can construct and audit a multi-hop trusted-relay QKD architecture, verify zero Shannon leakage of P_relay without K2, enforce automatic key abort on fiber eavesdropping, and articulate the insider-compromise boundary of classical trusted relays.

#### Quantitative Verification Metrics

| Metric | Baseline | Observed | Threshold / Target | Verdict |
| --- | --- | --- | --- | --- |
| Hop 1 Sifted Key (RIG-OH2 ↔ R1, 65 km) | 655 raw qubits | 336 bits (QBER 1.19%) | QBER <= 11.0% | **PASS** |
| Hop 2 Sifted Key (R1 ↔ CMD, 45 km) | 625 raw qubits | 336 bits (QBER 0.60%) | QBER <= 11.0% | **PASS** |
| Link-1 Eve Attack Guard (p_eve = 1.0) | Nominal < 2.5% QBER | 24.11% QBER | > 11.0% => ABORT | **ABORT TRIGGERED** |
| Trusted-Relay XOR Identity (P_relay ⊕ K2) | 336-bit K1 | K_e2e == K1 (True) | Exact Bitwise Match | **PASS** |
| OTP Telemetry Round-Trip (41 B / 328 b) | 41-byte ASCII Frame | Lossless=True (H=1.000 b) | M_dec == M, H ≈ 1.0 | **PASS** |
| Plaintext vs. Ciphertext 1-Bit Balance | Plaintext 39.0% ones | Ciphertext 49.1% ones | 44% – 56% Uniform | **PASS** |

#### Simulation Assumptions

- Hop 1 (65 km subsea) and Hop 2 (45 km metro) execute independent Qiskit Statevector BB84 sessions.
- All classical sifting and P_relay = K1 ⊕ K2 announcements are authenticated by Round 1 NIST ML-DSA signatures.
- Trusted Relay R1-ENNORE is physically secured inside an access-controlled coastal HSM enclave unless Insider Compromise is toggled.
- OTP key bits are strictly single-use (no key reuse across telemetry frames); continuous 60 Hz spatial twin streaming uses SHAKE-256 / AES-256-CTR key expansion.

#### Interpretation Guide

In Figure 1, compare the low QBER and high key yield of the 65 km and 45 km relayed hops against the severely attenuated 110 km direct span and the >11% QBER breach under Eve interception. In Figure 2, inspect how One-Time Pad XOR eliminates ASCII 0-bit bias and 8-bit periodicity spikes. In the Operations Console, test both threat toggles to contrast fiber-layer abort protection against relay-enclave insider risk.

#### GET Observation Questions & Answers

1. **Q:** Why does publishing P_relay = K1 ⊕ K2 over the ML-DSA authenticated classical channel leak zero information about K1?
   **A:** Because K2 is an independent, uniformly random 336-bit QKD key unknown to an external adversary. XORing K1 with K2 acts as a One-Time Pad over K1, so every bit of P_relay is marginally 50/50 and statistically independent of K1 (mutual information I(K1; P_relay) = 0).
2. **Q:** Why does toggling [Compromise Trusted Relay R1] keep Hop 1 and Hop 2 QBER green (< 3%) while still exposing K1?
   **A:** External fiber QBER only detects quantum state disturbance on the optical links A→R1 and R1→B. A trusted relay terminates the quantum channel and stores K1 and K2 in classical memory to compute K1 ⊕ K2, so an insider memory read at R1 bypasses fiber QBER detection—motivating HSMs or future quantum repeaters.
3. **Q:** What happens when Eve intercepts 100% of Hop 1 photons, and why is telemetry blocked before encryption?
   **A:** Intercept-resend in random bases introduces ~25% QBER on matched bases, exceeding the 11.0% Shor–Preskill threshold. TwinGuard aborts Hop 1 key distillation and blocks encryption so zero telemetry is ever protected by a compromised key.
4. **Q:** When should TwinGuard use raw QKD-OTP XOR versus AES-256-CTR seeded by SHAKE-256(K_e2e)?
   **A:** Raw QKD-OTP delivers information-theoretic secrecy for compact, high-consequence frames like the 41-byte RIG-OH2 alarm/valve state, whereas 60 Hz multi-megabit LiDAR/mesh twin streams exceed long-haul QKD bitrates and therefore expand K_e2e via SHAKE-256 into AES-256-CTR session keys.

#### Hardware & Model Limitations

- Ideal single-photon Statevector simulation omits multi-photon laser pulse splitting (PNS attacks) and decoy-state intensity modulation.
- Trusted-node XOR forwarding requires physical/HSM trust at R1-ENNORE until entanglement-swapping quantum repeaters mature.
- Key-reuse prohibition: reusing K_e2e in OTP mode allows known-plaintext recovery of K1; strict nonce/key-index counters are mandatory.

#### Conclusion

Combining Qiskit-verified two-hop BB84 key distillation, NIST ML-DSA classical authentication, and Shor–Preskill 11% abort guards enables resilient quantum-safe telemetry from Offshore Rig A through Coastal Relay R1 to Chennai Command B while clarifying exact trusted-node operational boundaries.

---

## 4. Comparative Protocol Matrix & Noise vs. Eavesdropping Separation

| Protocol | Quantum Resource | Sifting Efficiency (Ideal) | Security Principle | TwinGuard Role |
| --- | --- | --- | --- | --- |
| **BB84** | 4 states in 2 conjugate bases ($Z, X$) | ~50% | Non-orthogonal basis disturbance + Shor–Preskill $11\%$ QBER bound | Primary high-rate key link (Offshore Rig A ↔ Relay R1) |
| **B92** | 2 non-orthogonal states ($\|0\rangle, \|+\rangle$) | ~25% | Unambiguous state discrimination trade-off; minimal transmitter optics | Lightweight constrained subsea/edge sensor telemetry |
| **E91** | Bell-state entangled pairs ($\|\Phi^+\rangle$) | Variable + CHSH test | Monogamy of entanglement & Bell–CHSH inequality ($\|S\| > 2$, ideal $2\sqrt{2} \approx 2.828$) | Device-independent integrity audit across Coastal Relay R1 |

### Noise vs. Eavesdropping Separation Summary

- **Physical Channel Noise (Depolarizing / Attenuation):** Raises baseline QBER gradually with fiber distance or thermal drift, reducing net secret key rate $R = \max(0, 1 - 2H_2(\text{QBER}))$ while preserving expected CHSH/basis symmetry until SNR collapse.
- **Active Intercept–Resend Eavesdropping (Eve):** Introduces an irreducible $25\%$ error signature in matched BB84 bases ($p_{\text{intercept}} \times 0.25$), tripping the **Shor–Preskill $11\%$ QBER abort guard** and collapsing E91 CHSH correlation $|S|$ toward or below the classical Bell bound ($|S| \le 2$).
- **Classical Authentication Boundary:** All sifting announcements and QBER estimates are authenticated with **NIST ML-DSA**, preventing Eve from spoofing Alice or Bob on the classical fiber/RF side-channel.

---

## 5. Engineering & AI Verification Architecture (Jury Technical Defense)

1. **Immutable Vertical-Slice Contract (`src/module_contract.py`):** Every lab module `mod01`..`mod04` must return an exact 15-key dictionary validated at assembly and test time by `validate_module_dict()`. Schema drift or missing pedagogy/disclosure fields fail fast before rendering.
2. **Deterministic Seeded Qiskit Statevector Physics:** Core quantum circuits run on Qiskit's exact `Statevector` simulator with explicit PRNG seeds, ensuring reproducible QBER, sifting ratios, and CHSH $S$-values across local laptops, CI, and jury demonstrations.
3. **Elimination of AI Integration Drift:** Parallel module development is decoupled behind `src/module_contract.py` and `src/shared_theme.py`, and compiled deterministically by `scripts/assemble_app.py` into a single offline-ready `webapp/index.html` (+ local `webapp/plotly.min.js`), `QKD_Prototype.ipynb`, and `TECHNICAL_REPORT.md`.
4. **Strict Separation of Physics from UI Analogies:** Every module surfaces an explicit `simulator_disclosure` banner, `assumptions`, and `limitations` list so GET trainees and technical judges clearly distinguish ideal statevector quantum mechanics from offshore SCADA/digital-twin operational analogies and real-world photonic hardware constraints (e.g., PNS attacks, detector dead-time).
