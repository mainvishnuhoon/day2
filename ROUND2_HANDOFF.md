# TwinGuard QKD — Round 2 Handoff & Engineering Contract

**Project:** TwinGuard QKD — Securing Multi-Site Spatial Digital Twins & Offshore Plant Telemetry (+ GET Corporate Upskilling Lab)
**Competition:** VIT Chennai Quantum-Learn-A-Thon Round 2 Finals
**Architecture:** Zero-Touch Vertical-Slice Auto-Assembly (`src/modules/mod0*.py` → `scripts/assemble_app.py` → `webapp/`, `QKD_Prototype.ipynb`, `TECHNICAL_REPORT.md`)

---

## 1. Repository Layout

```text
.
├── .gitignore                  # Ignores caches/venvs/previews; NEVER ignores webapp/
├── requirements.txt            # qiskit>=1.0.0, numpy>=1.26.0, plotly>=5.20.0, pytest>=8.0.0
├── ROUND2_HANDOFF.md           # This contract & parallel integration guide
├── TECHNICAL_REPORT.md         # Auto-generated GFM technical defense report
├── QKD_Prototype.ipynb         # Auto-generated nbformat 4.5 notebook
├── src/
│   ├── __init__.py
│   ├── module_contract.py      # Immutable 15-key schema & strict validator
│   ├── shared_theme.py         # Swiss Precision dark theme, Plotly helpers & preview writer
│   └── modules/
│       ├── __init__.py
│       └── mod0X_<slug>.py     # Vertical-slice modules exporting render_module() -> dict
├── scripts/
│   └── assemble_app.py         # Zero-touch assembler (webapp + ipynb + report)
└── webapp/
    ├── plotly.min.js           # Local bundled Plotly JS (100% offline + Vercel ready)
    └── index.html              # Single-file dark editorial web app
```

---

## 2. Module Author Contract (`src/modules/mod0*.py`)

Every module file MUST:
1. Be named `src/modules/mod01_<slug>.py`, `mod02_<slug>.py`, etc. (lexicographically sorted by `assemble_app.py`).
2. Export `render_module() -> dict` returning a dictionary conforming strictly to `src/module_contract.validate_module_dict`.
3. Use `src/shared_theme.py` (`PALETTE`, `FONTS`, `apply_swiss_layout`, `render_plotly`) for all charts so visuals remain coherent across modules and resize cleanly across tabs.
4. Keep Qiskit Statevector simulation physics deterministic (seeded) and clearly separate simulated quantum mechanics from pedagogical UI analogies via `simulator_disclosure` and `assumptions`.
5. Never embed external Plotly CDN scripts inside `figures_html` or `interactive_html`; `webapp/index.html` loads `./plotly.min.js` once globally.

### Required 15 Keys
| Key | Type | Notes |
| --- | --- | --- |
| `id` | `str` | Two-digit string, e.g. `"01"` |
| `slug` | `str` | URL-safe identifier, e.g. `"bb84-eavesdrop-guard"` |
| `title` | `str` | Display title |
| `objective` | `str` | Core learning / engineering objective |
| `prerequisites` | `list[str]` | Prerequisite concepts |
| `learning_outcome` | `str` | Measurable GET trainee outcome |
| `simulator_disclosure` | `dict[str, str]` | Keys: `mode_label`, `simulator`, `qiskit_version`, `numpy_version` |
| `assumptions` | `list[str]` | Explicit channel/physics assumptions |
| `figures_html` | `list[dict[str, str]]` | Each item: `{"title", "caption", "html"}` via `render_plotly()` |
| `interactive_html` | `str` | Self-contained HTML/JS interactive lab bench card |
| `metrics_table` | `list[dict[str, str]]` | Each item: `{"metric", "baseline", "observed", "threshold_or_target", "verdict"}` |
| `observation_questions` | `list[dict[str, str]]` | Each item: `{"q", "a"}` |
| `interpretation_guide` | `str` | How to interpret charts & verdicts |
| `limitations` | `list[str]` | Hardware / simulator boundaries |
| `conclusion` | `str` | Engineering & operational takeaway |

---

## 3. Commands

```bash
# Re-assemble webapp/index.html, QKD_Prototype.ipynb, and TECHNICAL_REPORT.md
python scripts/assemble_app.py

# Run contract & module verification tests
pytest -q
```
