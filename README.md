# TwinGuard QKD

**Quantum-Safe Spatial Digital Twin Telemetry (`Offshore Rig RIG-OH2 → Coastal Relay R1-ENNORE → Chennai Command INTRINO-CMD`) & Corporate GET Upskilling Lab**

TwinGuard QKD is an interactive Quantum Key Distribution (QKD) simulation suite and operational security demonstrator built on **Qiskit `Statevector`** physics, **Plotly** 2D/3D visual analytics, and an offline-ready multi-tab web instrumentation bench. It pairs **Round 1 NIST ML-DSA** post-quantum classical-channel authentication with **Round 2 QKD** session-key distribution (`BB84`, `B92`, `E91`, `QRNG`, and `3-Node Trusted Relay`).

---

## Live Interactive Web App

- **Live Deployment:** https://day2-webapp.vercel.app/

Launch the full multi-module TwinGuard QKD simulator, Plotly telemetry analytics, and GET upskilling workbench directly in your browser.

---

## Architecture & Modules

| Module | File | Scope |
|---|---|---|
| **00 · Visual Storyboard** | `scripts/assemble_app.py` | 7-stage observable QKD walkthrough (`Alice → Channel/Eve → Bob → Telemetry`), live **"Why 11%?"** Key-Budget Bar (`1 - 2h(Q)`), and `? Glossary & Formulas` drawer |
| **01 · BB84 Simulation** | `src/modules/mod01_bb84.py` | Qiskit `Statevector` `+`/`×` basis encoding, sifting (~50% yield), and interactive photon sifting bench |
| **02 · QBER & Eavesdropping** | `src/modules/mod02_qber_eve.py` | 35-trial Monte Carlo sweeps separating physical fiber noise from Eve intercept-resend, Shor-Preskill **11% limit**, $r = 1 - 2h(Q)$, and 3D QBER surface |
| **03 · QRNG, B92 & E91** | `src/modules/mod03_qrng_b92_e91.py` | Qiskit Hadamard QRNG vs. weak mod-32 LCG (Shannon, Monobit, NIST Runs, `64×64` heatmaps), B92 two-state conclusive filter (~25% yield), and E91 $\|\Phi^+\rangle$ CHSH Bell test ($\|S\| \approx 2.828$ vs. $\le 2.0$) |
| **04 · TwinGuard Network** | `src/modules/mod04_trusted_node_app.py` | 3-node trusted relay (`K1 ⊕ K2`), OTP/AES-CTR telemetry encryption, **Attack Fiber Hop 1** auto-abort, and **Compromise Relay R1** assumption demo |

---

## Quick Start

```bash
pip install -r requirements.txt
pytest -v
python scripts/assemble_app.py
```

- **Live Web App:** https://day2-webapp.vercel.app/
- **Offline Web App:** Open `webapp/index.html` directly in any browser (bundles local `webapp/plotly.min.js`, zero internet required).
- **Executable Notebook:** `QKD_Prototype.ipynb`
- **Technical Report:** `TECHNICAL_REPORT.md`

### Static Deployment (Vercel)

Deployed live at https://day2-webapp.vercel.app/ from `webapp/` as a static site (do not deploy the repo root as a Python function):

- **Root Directory:** `webapp`
- **Framework Preset:** `Other`
- **Build Command:** *(empty)*

---

## Simulation Disclosure

All quantum protocols execute unitary `qiskit.QuantumCircuit` preparation and exact `qiskit.quantum_info.Statevector` Born-rule probability sampling (`np.random.default_rng`), paired with interactive educational visual models. No physical single-photon sources or superconducting detectors are claimed.
