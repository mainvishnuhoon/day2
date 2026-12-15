"""Zero-Touch Auto-Assembler for TwinGuard QKD.

Discovers src/modules/mod0*.py, validates each via src/module_contract.py,
and generates:
  1. webapp/plotly.min.js + webapp/index.html (offline-ready + Vercel static ready)
  2. QKD_Prototype.ipynb (nbformat 4.5 JSON with pre-populated text summaries)
  3. TECHNICAL_REPORT.md (reproducible GFM technical defense report)
"""

from __future__ import annotations

import html
import importlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import plotly
import pytest
import qiskit
from plotly.offline.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.module_contract import validate_module_dict
from src.shared_theme import FONTS, PALETTE

MODULES_DIR = ROOT / "src" / "modules"
WEBAPP_DIR = ROOT / "webapp"
NOTEBOOK_PATH = ROOT / "QKD_Prototype.ipynb"
REPORT_PATH = ROOT / "TECHNICAL_REPORT.md"


def discover_modules() -> list[tuple[str, dict[str, Any]]]:
    """Import and validate all src/modules/mod0*.py vertical-slice modules."""
    module_files = sorted(MODULES_DIR.glob("mod0*.py"))
    loaded: list[tuple[str, dict[str, Any]]] = []
    for path in module_files:
        import_name = f"src.modules.{path.stem}"
        if import_name in sys.modules:
            mod = importlib.reload(sys.modules[import_name])
        else:
            mod = importlib.import_module(import_name)
        if not hasattr(mod, "render_module"):
            raise AttributeError(
                f"Module '{import_name}' is missing required function render_module()."
            )
        payload = validate_module_dict(mod.render_module())
        loaded.append((import_name, payload))
    return loaded


def _verdict_badge_class(verdict: str) -> str:
    upper = verdict.upper()
    if any(tok in upper for tok in ("FAIL", "ABORT", "COMPROMISED", "BREACH", "REJECT")):
        return "badge-red"
    if any(tok in upper for tok in ("WARN", "DEGRADED", "MONITOR", "CAUTION")):
        return "badge-amber"
    if any(tok in upper for tok in ("PASS", "SAFE", "SECURE", "OK", "VERIFIED", "NOMINAL")):
        return "badge-green"
    return "badge-blue"


def _render_module_panel(mod: dict[str, Any], is_active: bool) -> str:
    disc = mod["simulator_disclosure"]
    prereqs = "".join(f"<li>{html.escape(item)}</li>" for item in mod["prerequisites"])
    assumptions = "".join(f"<li>{html.escape(item)}</li>" for item in mod["assumptions"])
    limitations = "".join(f"<li>{html.escape(item)}</li>" for item in mod["limitations"])

    figures_html = "".join(
        f"""
        <article class="figure-card">
          <div class="figure-header">
            <h3>{html.escape(fig_item["title"])}</h3>
            <span class="plate-tag mono">PLATE {fig_idx:02d}</span>
          </div>
          <div class="plot-container">{fig_item["html"]}</div>
          <p class="figure-caption">{html.escape(fig_item["caption"])}</p>
        </article>
        """
        for fig_idx, fig_item in enumerate(mod["figures_html"], start=1)
    )

    metrics_rows = "".join(
        f"""
        <tr>
          <td>{html.escape(row["metric"])}</td>
          <td class="mono">{html.escape(row["baseline"])}</td>
          <td class="mono">{html.escape(row["observed"])}</td>
          <td class="mono">{html.escape(row["threshold_or_target"])}</td>
          <td><span class="verdict-pill {_verdict_badge_class(row["verdict"])}">{html.escape(row["verdict"])}</span></td>
        </tr>
        """
        for row in mod["metrics_table"]
    )

    qa_items = "".join(
        f"""
        <details class="qa-item">
          <summary>{html.escape(qa["q"])}</summary>
          <div class="qa-answer">{html.escape(qa["a"])}</div>
        </details>
        """
        for qa in mod["observation_questions"]
    )

    active_cls = " is-active" if is_active else ""
    hidden_attr = "" if is_active else " hidden"

    return f"""
    <section id="panel-{html.escape(mod['id'])}" class="tab-panel{active_cls}" role="tabpanel" aria-labelledby="tab-{html.escape(mod['id'])}"{hidden_attr}>
      <header class="module-hero">
        <h2 class="module-title">{html.escape(mod["title"])}</h2>
        <div class="disclosure-banner">
          <span class="disclosure-pill">{html.escape(disc["mode_label"])}</span>
          <span class="mono disclosure-meta">
            Simulator: {html.escape(disc["simulator"])} · Qiskit {html.escape(disc["qiskit_version"])} · NumPy {html.escape(disc["numpy_version"])}
          </span>
        </div>
      </header>

      <div class="ledger-grid">
        <div class="ledger-cell">
          <div class="section-label">Objective</div>
          <p class="ledger-copy">{html.escape(mod["objective"])}</p>
        </div>
        <div class="ledger-cell">
          <div class="section-label">Prerequisites</div>
          <ul class="clean-list">{prereqs}</ul>
        </div>
        <div class="ledger-cell">
          <div class="section-label">Expected Learning Outcome</div>
          <p class="ledger-copy">{html.escape(mod["learning_outcome"])}</p>
        </div>
      </div>

      <section class="instrument-stage lab-bench-card" aria-label="Interactive Instrument Bench">
        <div class="instrument-bar">
          <span class="instrument-title mono">INTERACTIVE INSTRUMENT BENCH</span>
          <span class="instrument-live mono"><span class="live-dot" aria-hidden="true"></span>LIVE SIMULATION</span>
        </div>
        <div class="lab-bench-body">{mod["interactive_html"]}</div>
      </section>

      <div class="figures-grid">
        {figures_html}
      </div>

      <section class="metrics-section" aria-label="Quantitative Verification">
        <div class="section-label">Quantitative Verification &amp; Raw / Sifted Metrics</div>
        <div class="table-scroll">
          <table class="metrics-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Baseline</th>
                <th>Observed</th>
                <th>Threshold / Target</th>
                <th>Verdict</th>
              </tr>
            </thead>
            <tbody>{metrics_rows}</tbody>
          </table>
        </div>
      </section>

      <div class="spread-grid">
        <div class="spread-cell">
          <div class="section-label">Interpretation Guide</div>
          <p class="guide-copy">{html.escape(mod["interpretation_guide"])}</p>
        </div>
        <div class="spread-cell">
          <div class="section-label">GET Trainee Observation Questions</div>
          <div class="qa-list">{qa_items}</div>
        </div>
      </div>

      <div class="ledger-grid">
        <div class="ledger-cell">
          <div class="section-label">Simulation Assumptions</div>
          <ul class="clean-list">{assumptions}</ul>
        </div>
        <div class="ledger-cell">
          <div class="section-label">Hardware &amp; Model Limitations</div>
          <ul class="clean-list">{limitations}</ul>
        </div>
        <div class="ledger-cell">
          <div class="section-label">Conclusion &amp; TwinGuard Takeaway</div>
          <p class="ledger-copy">{html.escape(mod["conclusion"])}</p>
        </div>
      </div>
    </section>
    """


def _render_visual_journey_panel() -> str:
    """Render Panel 00: Non-Technical 7-Stage Visual Storyboard + Live 'Why 11%?' Key-Budget Bar."""
    return """
    <section id="panel-00" class="tab-panel is-active" role="tabpanel" aria-labelledby="tab-00">
      <div class="module-hero">
        <h2 class="module-title">End-to-End Visual Storyboard &amp; The 11% Security Limit</h2>
        <div class="disclosure-banner">
          <span class="disclosure-pill">Educational Visual Model &middot; 7-Stage Protocol Flow</span>
          <span class="mono disclosure-meta">
            Non-technical visual walkthrough of all 7 QKD stages · Exact Qiskit Statevector simulations live in Modules 01–04
          </span>
        </div>
      </div>

      <!-- 7-Stage Observable QKD Pipeline -->
      <article class="instrument-stage journey-stage">
        <div class="instrument-bar">
          <div class="instrument-title mono">7-STAGE OBSERVABLE QKD JOURNEY · ALICE &rarr; CHANNEL / EVE &rarr; BOB &rarr; TELEMETRY</div>
          <div class="instrument-live mono"><span class="live-dot"></span>INTERACTIVE STORYBOARD</div>
        </div>
        <div class="journey-body">
          <div class="journey-controls">
            <div class="journey-btn-group">
              <button type="button" id="jrn-play" class="jrn-btn jrn-btn-primary">Auto-Play All 7 Stages</button>
              <button type="button" id="jrn-prev" class="jrn-btn">Previous</button>
              <button type="button" id="jrn-next" class="jrn-btn">Next Stage</button>
            </div>
            <label class="jrn-toggle mono" for="jrn-eve-toggle">
              <input type="checkbox" id="jrn-eve-toggle" />
              <span>Simulate Eve Eavesdropping on Subsea Fiber</span>
            </label>
          </div>

          <div class="journey-track" id="jrn-track" role="list" aria-label="7 QKD Protocol Stages">
            <button type="button" class="jrn-node is-current" data-stage="0" role="listitem">
              <span class="jrn-step mono">01</span>
              <span class="jrn-name">Alice Prepares</span>
              <span class="jrn-sub">QRNG + Filters</span>
            </button>
            <button type="button" class="jrn-node" data-stage="1" role="listitem">
              <span class="jrn-step mono">02</span>
              <span class="jrn-name">Quantum Fiber</span>
              <span class="jrn-sub" id="jrn-eve-sub">Clean 65 km Link</span>
            </button>
            <button type="button" class="jrn-node" data-stage="2" role="listitem">
              <span class="jrn-step mono">03</span>
              <span class="jrn-name">Bob Measures</span>
              <span class="jrn-sub">Random Bases</span>
            </button>
            <button type="button" class="jrn-node" data-stage="3" role="listitem">
              <span class="jrn-step mono">04</span>
              <span class="jrn-name">Basis Compare</span>
              <span class="jrn-sub">ML-DSA Signed</span>
            </button>
            <button type="button" class="jrn-node" data-stage="4" role="listitem">
              <span class="jrn-step mono">05</span>
              <span class="jrn-name">Key Sifting</span>
              <span class="jrn-sub">~50% Matches</span>
            </button>
            <button type="button" class="jrn-node" data-stage="5" role="listitem">
              <span class="jrn-step mono">06</span>
              <span class="jrn-name">QBER Check</span>
              <span class="jrn-sub">11% Gate</span>
            </button>
            <button type="button" class="jrn-node" data-stage="6" role="listitem">
              <span class="jrn-step mono">07</span>
              <span class="jrn-name">Encrypted Twin</span>
              <span class="jrn-sub">Relay + OTP</span>
            </button>
          </div>

          <!-- Visual Stage Theater -->
          <div class="journey-theater">
            <div class="journey-visual" id="jrn-visual" aria-live="polite"></div>
            <div class="journey-narrator">
              <div class="jrn-stage-meta mono" id="jrn-meta">STAGE 01 OF 07 · OFFSHORE RIG RIG-OH2</div>
              <h3 class="jrn-stage-title" id="jrn-title">Alice Encodes Random Bits onto Single Photons</h3>
              <p class="jrn-plain" id="jrn-plain"></p>
              <div class="jrn-impact">
                <div class="section-label">Why This Matters for TwinGuard Offshore Operations</div>
                <p id="jrn-impact-text"></p>
              </div>
              <div class="jrn-actions">
                <button type="button" id="jrn-jump-btn" class="jrn-btn jrn-btn-link">Inspect Full Qiskit Lab &rarr;</button>
                <button type="button" id="jrn-open-glossary" class="jrn-btn">Open ? Glossary &amp; Math</button>
              </div>
            </div>
          </div>
        </div>
      </article>

      <!-- Live "Why 11%?" Key-Budget Bar -->
      <article class="instrument-stage budget-stage" id="why-11-section">
        <div class="instrument-bar">
          <div class="instrument-title mono">LIVE "WHY 11%?" KEY-BUDGET VISUALIZER · 100% SIFTED KEY = h(Q) + h(Q) + SECRET KEY</div>
          <div class="mono budget-status-pill" id="kb-status-pill">SECURE · 66.3% USABLE KEY</div>
        </div>
        <div class="budget-body">
          <div class="budget-header-grid">
            <div>
              <h3 class="budget-title">Watch What Happens to Your Key as Fiber Errors Rise</h3>
              <p class="budget-lead">
                Every bit kept after sifting must pay two unavoidable security taxes: <strong>Error Correction</strong>
                (fixing mismatches between Alice &amp; Bob) and <strong>Privacy Amplification</strong> (erasing anything Eve
                could have learned). Slide QBER to <strong>11.0%</strong> to see why the green Secret Key vanishes to zero.
              </p>
            </div>
            <div class="budget-presets" role="group" aria-label="QBER Presets">
              <button type="button" class="kb-preset" data-q="0">0.0% Ideal Lab</button>
              <button type="button" class="kb-preset is-active" data-q="2.5">2.5% Subsea Fiber</button>
              <button type="button" class="kb-preset" data-q="11.0">11.0% Cutoff</button>
              <button type="button" class="kb-preset" data-q="25.0">25.0% Full Eve</button>
            </div>
          </div>

          <div class="budget-slider-row">
            <label for="kb-qber-slider" class="mono">Observed QBER (Q): <strong id="kb-q-label">2.5%</strong></label>
            <input type="range" id="kb-qber-slider" min="0" max="25" step="0.1" value="2.5" />
            <div class="budget-ticks mono">
              <span>0% Ideal</span>
              <span>5% Noisy</span>
              <span class="tick-cutoff">11.0% Shor-Preskill Limit</span>
              <span>25% Full Eve</span>
            </div>
          </div>

          <!-- Visual 100% Stacked Key-Budget Bar -->
          <div class="kb-bar-wrap" aria-label="Sifted Key Budget Breakdown">
            <div class="kb-bar" id="kb-bar">
              <div class="kb-seg kb-ec" id="kb-seg-ec" style="width: 16.9%;">
                <span class="mono" id="kb-txt-ec">EC 16.9%</span>
              </div>
              <div class="kb-seg kb-pa" id="kb-seg-pa" style="width: 16.9%;">
                <span class="mono" id="kb-txt-pa">PA 16.9%</span>
              </div>
              <div class="kb-seg kb-sk" id="kb-seg-sk" style="width: 66.3%;">
                <span class="mono" id="kb-txt-sk">Secret Key 66.3%</span>
              </div>
            </div>
          </div>

          <div class="kb-cards">
            <div class="kb-metric">
              <div class="kb-metric-label mono"><span class="kb-swatch kb-sw-ec"></span>Error Correction Cost h(Q)</div>
              <div class="kb-metric-val mono" id="kb-val-ec">16.9%</div>
              <div class="kb-metric-desc">Public parity bits spent reconciling noisy bits between Rig A &amp; Relay R1.</div>
            </div>
            <div class="kb-metric">
              <div class="kb-metric-label mono"><span class="kb-swatch kb-sw-pa"></span>Privacy Amplification Cost h(Q)</div>
              <div class="kb-metric-val mono" id="kb-val-pa">16.9%</div>
              <div class="kb-metric-desc">Key compression sacrificed to strip Eve's maximum possible information to zero.</div>
            </div>
            <div class="kb-metric">
              <div class="kb-metric-label mono"><span class="kb-swatch kb-sw-sk"></span>Usable Secret Key r = 1 &minus; 2h(Q)</div>
              <div class="kb-metric-val mono" id="kb-val-sk">66.3%</div>
              <div class="kb-metric-desc" id="kb-verdict-copy">Healthy margin: key is distilled and forwarded to encrypt live plant telemetry.</div>
            </div>
          </div>
        </div>
      </article>

      <!-- Non-Technical Executive & GET Upskilling Framing -->
      <div class="ledger-grid">
        <article class="ledger-cell">
          <div class="section-label">Why Spatial Digital Twins Need This</div>
          <p class="ledger-copy">
            Offshore rigs and industrial plants stream real-time pressure, valve, and safety telemetry to mainland
            command twins. A harvested fiber tap today could be decrypted later by quantum computers; QKD detects
            tapping live via physics and rotates unbreakable session keys.
          </p>
        </article>
        <article class="ledger-cell">
          <div class="section-label">Round 1 PQC + Round 2 QKD Synergy</div>
          <p class="ledger-copy">
            QKD needs an authenticated public channel so an attacker cannot impersonate Alice or Bob during basis
            comparison. TwinGuard pairs our Round 1 <strong>NIST ML-DSA</strong> post-quantum signatures (identity)
            with Round 2 <strong>BB84 / B92 / E91</strong> physics (session key distribution).
          </p>
        </article>
        <article class="ledger-cell">
          <div class="section-label">Built for Corporate GET Upskilling</div>
          <p class="ledger-copy">
            New engineering trainees start here on the visual 7-stage storyboard, test intuition on the "Why 11%?"
            budget bar, open the <strong>? Glossary</strong> anytime, and progress through Modules 01–04 with
            hands-on interactive benches and self-check questions.
          </p>
        </article>
      </div>
    </section>
    """


def _render_glossary_drawer() -> str:
    """Render the slide-over '? Glossary & Formulas' + Facilitator Guide Drawer."""
    return """
  <div id="glossary-backdrop" class="drawer-backdrop" hidden></div>
  <aside id="glossary-drawer" class="glossary-drawer" role="dialog" aria-modal="true" aria-labelledby="glossary-title" hidden>
    <div class="drawer-head">
      <div>
        <h2 id="glossary-title" class="drawer-title">Glossary, Formulas &amp; Demo Guide</h2>
        <p class="drawer-sub mono">Instant reference for GET trainees, faculty Q&amp;A, and live judging</p>
      </div>
      <button type="button" id="glossary-close" class="drawer-close mono" aria-label="Close Glossary">ESC &times;</button>
    </div>

    <div class="drawer-tabs" role="tablist">
      <button type="button" class="drawer-tab is-active" data-dtab="dpanel-glossary">Core Terms &amp; Formulas</button>
      <button type="button" class="drawer-tab" data-dtab="dpanel-facilitator">Facilitator &amp; Demo Guide</button>
    </div>

    <div id="dpanel-glossary" class="drawer-body drawer-pane is-active">
      <article class="g-item">
        <div class="g-top">
          <h3>QBER — Quantum Bit Error Rate</h3>
          <span class="g-formula mono">Q = errors / sifted_bits</span>
        </div>
        <p>Fraction of mismatched bits between Alice and Bob after basis sifting. Natural subsea fiber stays near ~2%; full Eve intercept-resend spikes QBER to ~25%.</p>
      </article>

      <article class="g-item">
        <div class="g-top">
          <h3>11% Shor-Preskill Cutoff</h3>
          <span class="g-formula mono">r = max(0, 1 &minus; 2h(Q))</span>
        </div>
        <p>The asymptotic security limit of BB84. At Q = 11.00%, binary entropy h(Q) reaches 0.50, so error correction + privacy amplification consume 100% of the key &rarr; automatic abort.</p>
      </article>

      <article class="g-item">
        <div class="g-top">
          <h3>H4 — 4-Bit Block Shannon Entropy</h3>
          <span class="g-formula mono">H4 = &minus;(1/4) &Sigma; p_i log2(p_i)</span>
        </div>
        <p>Measures randomness across 4-bit patterns (16 symbols). Catches weak classical PRNGs (like mod-32 LCG) that fool simple 50/50 monobit balance checks but exhibit periodic stripes.</p>
      </article>

      <article class="g-item">
        <div class="g-top">
          <h3>B92 Two-State Protocol</h3>
          <span class="g-formula mono">|0&gt;, |+&gt; &rarr; ~25% Yield</span>
        </div>
        <p>Uses only two non-orthogonal states instead of BB84's four. Bob discards ~75% inconclusive results (m = 0) and keeps ~25% conclusive detections (m = 1) — ideal for simpler edge hardware.</p>
      </article>

      <article class="g-item">
        <div class="g-top">
          <h3>CHSH |S| Bell Parameter (E91)</h3>
          <span class="g-formula mono">|S| = 2&radic;2 &approx; 2.828 vs &le; 2.0</span>
        </div>
        <p>Tests quantum entanglement across Bell pairs |&Phi;+&gt;. No classical local-hidden-variable eavesdropper can exceed |S| = 2.0; Eve breaks entanglement and collapses |S| toward 1.414.</p>
      </article>

      <article class="g-item">
        <div class="g-top">
          <h3>XOR Trusted Relay</h3>
          <span class="g-formula mono">P_relay = K1 &oplus; K2</span>
        </div>
        <p>Extends QKD beyond single-fiber attenuation limits by linking Hop 1 (K1) and Hop 2 (K2). External eavesdroppers learn zero bits from P_relay, but the relay node itself must be physically trusted.</p>
      </article>

      <article class="g-item">
        <div class="g-top">
          <h3>NIST ML-DSA (Round 1 PQC Bridge)</h3>
          <span class="g-formula mono">FIPS 204 Lattice Signature</span>
        </div>
        <p>Post-quantum digital signatures that authenticate Alice, Relay R1, and Bob on the classical basis-sifting channel — preventing Man-in-the-Middle attacks while QKD generates session keys.</p>
      </article>
    </div>

    <div id="dpanel-facilitator" class="drawer-body drawer-pane" hidden>
      <article class="g-item">
        <h3>3-Minute Live Demo Path</h3>
        <p><strong>1. Storyboard (Tab 00):</strong> Step through the 7 stages with Eve OFF then ON, and slide QBER to 11.0% on the Key-Budget Bar to show Secret Key hitting 0%.</p>
        <p><strong>2. BB84 &amp; QBER (Tabs 01–02):</strong> Run an Eve batch in Tab 01, then show 35-trial Monte Carlo error bars and the rotatable 3D QBER surface in Tab 02.</p>
        <p><strong>3. QRNG, B92 &amp; E91 (Tab 03):</strong> Contrast QRNG vs striped LCG heatmaps, step B92 conclusive filtering, and drag the E91 CHSH slider below 2.0.</p>
        <p><strong>4. TwinGuard Telemetry (Tab 04):</strong> Toggle <em>Attack Fiber Hop 1</em> (auto-abort) and <em>Compromise Relay R1</em> (trusted-node RAM assumption).</p>
      </article>
      <article class="g-item">
        <h3>Keyboard Shortcuts</h3>
        <p class="mono">0 = Visual Storyboard &amp; Why 11%?<br/>1 / 2 / 3 / 4 = Modules 01–04<br/>? = Toggle Glossary Drawer<br/>ESC = Close Drawer</p>
      </article>
      <article class="g-item">
        <h3>Simulation vs. Hardware Honesty</h3>
        <p>Tab 00 uses an educational visual storyboard; Modules 01–04 run exact Qiskit Statevector unitary evolution &amp; seeded Born-rule sampling (16/16 pytest verified), not physical single-photon detectors.</p>
      </article>
    </div>
  </aside>
    """


def _render_empty_shell() -> str:
    return """
    <section class="empty-shell">
      <h2 class="module-title">Awaiting Vertical-Slice QKD Modules (<code>src/modules/mod0*.py</code>)</h2>
      <p class="ledger-copy">
        The TwinGuard QKD auto-assembler, immutable 15-key contract validator, Obsidian Instrumentation theme,
        and offline Plotly runtime (<code>webapp/plotly.min.js</code>) are verified and ready.
      </p>
      <div class="disclosure-banner">
        <span class="disclosure-pill">Zero-Touch Auto-Discovery</span>
        <span class="mono disclosure-meta">
          Drop any <code>src/modules/mod01_*.py</code> – <code>mod04_*.py</code> exporting <code>render_module()</code> and re-run <code>python scripts/assemble_app.py</code>.
        </span>
      </div>
    </section>
    """


def build_webapp(modules: list[tuple[str, dict[str, Any]]]) -> None:
    """Write webapp/plotly.min.js and webapp/index.html."""
    WEBAPP_DIR.mkdir(parents=True, exist_ok=True)
    plotly_js_path = WEBAPP_DIR / "plotly.min.js"
    plotly_js_path.write_text(get_plotlyjs(), encoding="utf-8")

    if modules:
        journey_tab = """
            <button
              id="tab-00"
              class="tab-btn is-active"
              role="tab"
              aria-selected="true"
              aria-controls="panel-00"
              data-target="panel-00"
              type="button"
            >
              <span class="tab-id mono">00</span>
              <span class="tab-label">Visual 7-Stage Journey &amp; Why 11%?</span>
            </button>
        """
        tab_buttons = journey_tab + "".join(
            f"""
            <button
              id="tab-{html.escape(mod['id'])}"
              class="tab-btn"
              role="tab"
              aria-selected="false"
              aria-controls="panel-{html.escape(mod['id'])}"
              data-target="panel-{html.escape(mod['id'])}"
              type="button"
            >
              <span class="tab-id mono">{idx + 1:02d}</span>
              <span class="tab-label">{html.escape(mod['title'])}</span>
            </button>
            """
            for idx, (_, mod) in enumerate(modules)
        )
        tab_panels = _render_visual_journey_panel() + "".join(
            _render_module_panel(mod, False) for _, mod in modules
        )
        nav_rail = f"""
        <div class="nav-rail">
          <div class="nav-rail-inner">
            <nav class="tab-bar" role="tablist" aria-label="TwinGuard QKD Lab Modules">
              {tab_buttons}
            </nav>
            <button type="button" id="nav-glossary-btn" class="glossary-trigger mono" aria-haspopup="dialog" aria-controls="glossary-drawer" title="Open Glossary & Formulas (?)">
              <span class="glossary-q">?</span>
              <span>Glossary</span>
            </button>
          </div>
        </div>
        """
        main_content = f"""
        <div class="panels-wrap">
          {tab_panels}
        </div>
        """
    else:
        nav_rail = ""
        main_content = _render_empty_shell()

    glossary_drawer = _render_glossary_drawer()

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>TwinGuard QKD — Quantum-Safe Spatial Digital Twin Telemetry &amp; GET Lab</title>
  <link
    rel="stylesheet"
    href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap"
    media="print"
    onload="this.media='all'"
  />
  <script src="./plotly.min.js"></script>
  <style>
    :root {{
      --bg: {PALETTE["bg"]};
      --surface: {PALETTE["surface"]};
      --surface-alt: {PALETTE["surface_alt"]};
      --border: {PALETTE["border"]};
      --grid: {PALETTE["grid"]};
      --text: {PALETTE["text"]};
      --muted: {PALETTE["muted"]};
      --blue: {PALETTE["blue"]};
      --red: {PALETTE["red"]};
      --green: {PALETTE["green"]};
      --amber: {PALETTE["amber"]};
      --font-serif: {FONTS["serif"]};
      --font-sans: {FONTS["sans"]};
      --font-mono: {FONTS["mono"]};
    }}
    * {{ box-sizing: border-box; }}
    ::selection {{
      background: rgba(91, 164, 245, 0.28);
      color: var(--text);
    }}
    html, body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--font-sans);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
      scrollbar-color: #2E3644 var(--bg);
    }}
    ::-webkit-scrollbar {{
      width: 10px;
      height: 10px;
    }}
    ::-webkit-scrollbar-track {{
      background: var(--bg);
    }}
    ::-webkit-scrollbar-thumb {{
      background: #28303D;
      border-radius: 5px;
      border: 2px solid var(--bg);
    }}
    ::-webkit-scrollbar-thumb:hover {{
      background: #3A4556;
    }}
    input, select, textarea {{
      accent-color: var(--blue);
    }}
    :focus-visible {{
      outline: 2px solid var(--blue);
      outline-offset: 2px;
    }}
    .mono {{
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
    }}

    /* Full-Bleed Recessed Obsidian Masthead */
    .masthead {{
      background-color: #0A0C0F;
      background-color: #0A0C0F;
      border-bottom: 1px solid var(--border);
    }}
    .masthead-inner {{
      max-width: 1360px;
      margin: 0 auto;
      padding: 34px 28px 28px;
      display: grid;
      grid-template-columns: 1.4fr 1fr;
      gap: 36px;
      align-items: end;
    }}
    .brand-title {{
      font-family: var(--font-serif);
      font-size: clamp(2.8rem, 4.8vw, 4.3rem);
      font-weight: 400;
      letter-spacing: -0.025em;
      line-height: 1.02;
      margin: 0;
      color: var(--text);
      text-wrap: balance;
    }}
    .brand-subtitle {{
      margin: 12px 0 0;
      color: var(--muted);
      font-style: normal;
      font-size: 0.98rem;
      line-height: 1.55;
      max-width: 58ch;
    }}
    .badge-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 18px;
    }}
    .header-badge {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-family: var(--font-mono);
      font-size: 0.78rem;
      padding: 4px 10px;
      border-radius: 999px;
      background: #11151B;
      border: 1px solid var(--border);
      color: var(--text);
      letter-spacing: 0.02em;
    }}
    .status-dot {{
      width: 6px;
      height: 6px;
      border-radius: 50%;
      flex-shrink: 0;
    }}
    .dot-blue {{ background: var(--blue); }}
    .dot-green {{ background: var(--green); }}
    .dot-amber {{ background: var(--amber); }}

    /* Hairline-Divided System Spec Ledger */
    .spec-ledger {{
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      border-top: 1px solid var(--border);
    }}
    .spec-cell {{
      padding: 13px 16px 13px 0;
      border-bottom: 1px solid var(--border);
      min-width: 0;
    }}
    .spec-cell:nth-child(2n) {{
      padding-left: 18px;
      padding-right: 0;
      border-left: 1px solid var(--border);
    }}
    .spec-key {{
      font-family: var(--font-mono);
      font-size: 0.69rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 4px;
    }}
    .spec-val {{
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
      font-size: 0.83rem;
      font-weight: 500;
      color: var(--text);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}

    /* Sticky Precision Navigation Rail */
    .nav-rail {{
      position: sticky;
      top: 0;
      z-index: 50;
      background: #0E1013;
      padding: 6px 0;
      border-bottom: 1px solid var(--border);
    }}
    .nav-rail-inner {{
      max-width: 1360px;
      margin: 0 auto;
      padding: 0 28px;
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      align-items: stretch;
      gap: 12px;
    }}
    .tab-bar {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 0;
    }}
    .glossary-trigger {{
      appearance: none;
      background: #13171D;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px 14px;
      margin: 6px 0;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      transition: border-color 0.15s ease, background 0.15s ease;
    }}
    .glossary-trigger:hover {{
      border-color: var(--blue);
      background: #181E27;
    }}
    .glossary-q {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 20px;
      height: 20px;
      border-radius: 50%;
      background: rgba(91, 164, 245, 0.16);
      color: #79B8FF;
      font-weight: 700;
    }}
    .tab-btn {{
      appearance: none;
      width: 100%;
      background: transparent;
      color: var(--muted);
      border: none;
      border-bottom: 2px solid transparent;
      padding: 14px 16px;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 10px;
      text-align: left;
      font-family: var(--font-sans);
      font-size: 0.86rem;
      font-weight: 500;
      transition: color 0.15s ease, background 0.15s ease, border-color 0.15s ease;
    }}
    .tab-btn:not(:last-child) {{
      border-right: 1px solid rgba(38, 44, 54, 0.7);
    }}
    .tab-btn:hover {{
      color: var(--text);
      background: rgba(255, 255, 255, 0.025);
    }}
    .tab-btn.is-active {{
      color: var(--text);
      background: rgba(91, 164, 245, 0.06);
      border-bottom-color: var(--blue);
    }}
    .tab-id {{
      font-size: 0.73rem;
      font-weight: 600;
      color: var(--muted);
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid var(--border);
      padding: 2px 6px;
      border-radius: 4px;
      flex-shrink: 0;
      transition: color 0.15s ease, background 0.15s ease, border-color 0.15s ease;
    }}
    .tab-btn.is-active .tab-id {{
      color: var(--blue);
      background: rgba(91, 164, 245, 0.14);
      border-color: rgba(91, 164, 245, 0.35);
    }}
    .tab-label {{
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      min-width: 0;
    }}

    /* Main Shell & Editorial Module Panels */
    .page-shell {{
      max-width: 1360px;
      margin: 0 auto;
      padding: 0 28px 64px;
    }}
    @keyframes panelEnter {{
      from {{
        opacity: 0;
        transform: translateY(6px);
      }}
      to {{
        opacity: 1;
        transform: translateY(0);
      }}
    }}
    .tab-panel {{
      display: none;
      gap: 24px;
    }}
    .tab-panel.is-active {{
      display: grid;
      animation: panelEnter 220ms cubic-bezier(0.16, 1, 0.3, 1);
    }}

    /* Open Module Header */
    .module-hero {{
      padding: 28px 0 22px;
      border-bottom: 1px solid var(--border);
    }}
    .module-title {{
      font-family: var(--font-serif);
      font-size: clamp(2rem, 3vw, 2.65rem);
      font-weight: 400;
      letter-spacing: -0.015em;
      margin: 0 0 14px;
      line-height: 1.1;
      text-wrap: balance;
    }}
    .disclosure-banner {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      padding: 10px 14px;
      background: #11151B;
      border: 1px solid var(--border);
      border-radius: 6px;
    }}
    .disclosure-pill {{
      font-family: var(--font-mono);
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--blue);
      background: rgba(91, 164, 245, 0.12);
      border: 1px solid rgba(91, 164, 245, 0.25);
      padding: 2px 8px;
      border-radius: 4px;
    }}
    .disclosure-meta {{
      font-size: 0.81rem;
      color: var(--muted);
    }}

    .section-label {{
      font-family: var(--font-mono);
      font-size: 0.72rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 10px;
    }}

    /* Hairline-Divided 3-Column Pedagogy Ledger */
    .ledger-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 0;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
    }}
    .ledger-cell {{
      padding: 22px 24px;
      min-width: 0;
    }}
    .ledger-cell:first-child {{
      padding-left: 0;
    }}
    .ledger-cell:last-child {{
      padding-right: 0;
    }}
    .ledger-cell:not(:last-child) {{
      border-right: 1px solid var(--border);
    }}
    .ledger-copy {{
      margin: 0;
      color: var(--text);
      font-size: 0.94rem;
    }}
    .clean-list {{
      margin: 0;
      padding-left: 18px;
      color: var(--text);
      font-size: 0.93rem;
    }}
    .clean-list li {{
      margin-bottom: 6px;
    }}
    .clean-list li:last-child {{
      margin-bottom: 0;
    }}

    /* Elevated Primary Instrument Stage */
    .instrument-stage {{
      background: #13171D;
      border: 1px solid #2A3240;
      border-radius: 10px;
      box-shadow: 0 18px 44px rgba(0, 0, 0, 0.42);
      overflow: hidden;
      min-width: 0;
    }}
    .instrument-bar {{
      background: #0D1015;
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }}
    .instrument-title {{
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.05em;
      color: var(--text);
    }}
    .instrument-live {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 0.72rem;
      letter-spacing: 0.08em;
      color: var(--muted);
    }}
    .live-dot {{
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--green);
    }}
    .lab-bench-body {{
      padding: 22px;
    }}
    .mod04-registers > :last-child {{
      grid-column: 1 / -1;
    }}
    .mod01-table-wrap {{
      padding: 10px 14px;
    }}

    /* Museum-Grade Editorial Figure Plates */
    .figures-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 22px;
    }}
    .figure-card {{
      background: #13171D;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 20px 22px;
      min-width: 0;
    }}
    .figure-header {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 16px;
      padding-bottom: 12px;
      margin-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }}
    .figure-header h3 {{
      margin: 0;
      font-size: 1rem;
      font-weight: 600;
      color: var(--text);
    }}
    .plate-tag {{
      font-size: 0.78rem;
      letter-spacing: 0.05em;
      color: var(--muted);
      flex-shrink: 0;
    }}
    .plot-container {{
      width: 100%;
      overflow: hidden;
    }}
    .plot-container .js-plotly-plot,
    .plot-container .plotly-graph-div {{
      width: 100% !important;
    }}
    .figure-caption {{
      margin: 12px 0 0;
      font-size: 0.86rem;
      color: var(--muted);
      max-width: 82ch;
    }}

    /* Swiss Scientific Metrics Ledger */
    .metrics-section {{
      padding: 6px 0 2px;
      min-width: 0;
    }}
    .table-scroll {{
      overflow-x: auto;
      padding: 10px 14px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #0F1318;
    }}
    .metrics-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
      font-variant-numeric: tabular-nums;
    }}
    .metrics-table thead tr {{
      background: #11151B;
    }}
    .metrics-table th,
    .metrics-table td {{
      padding: 11px 14px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }}
    .metrics-table tbody tr:last-child td {{
      border-bottom: none;
    }}
    .metrics-table tbody tr {{
      transition: background 0.12s ease;
    }}
    .metrics-table tbody tr:hover {{
      background: rgba(255, 255, 255, 0.025);
    }}
    .metrics-table th {{
      font-family: var(--font-mono);
      font-size: 0.73rem;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--muted);
      font-weight: 500;
    }}
    .verdict-pill {{
      display: inline-block;
      font-family: var(--font-mono);
      font-size: 0.78rem;
      font-weight: 600;
      padding: 2px 9px;
      border-radius: 999px;
      border: 1px solid transparent;
      white-space: nowrap;
    }}
    .badge-green {{
      color: #4CD462;
      background: rgba(76, 212, 98, 0.12);
      border-color: rgba(76, 212, 98, 0.36);
    }}
    .badge-red {{
      color: #F48781;
      background: rgba(244, 135, 129, 0.14);
      border-color: rgba(244, 135, 129, 0.4);
    }}
    .badge-amber {{
      color: #F0BE52;
      background: rgba(240, 190, 82, 0.13);
      border-color: rgba(240, 190, 82, 0.38);
    }}
    .badge-blue {{
      color: #79B8FF;
      background: rgba(121, 184, 255, 0.13);
      border-color: rgba(121, 184, 255, 0.38);
    }}

    /* Interpretation Guide + Custom GET Q&A Spread */
    .spread-grid {{
      display: grid;
      grid-template-columns: 1fr 1.15fr;
      gap: 0;
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
    }}
    .spread-cell {{
      min-width: 0;
    }}
    .spread-cell:first-child {{
      padding: 22px 26px 22px 0;
      border-right: 1px solid var(--border);
    }}
    .spread-cell:last-child {{
      padding: 22px 0 22px 26px;
    }}
    .guide-copy {{
      margin: 0;
      color: var(--text);
      font-size: 0.94rem;
      max-width: 68ch;
      line-height: 1.6;
    }}
    .qa-list {{
      display: grid;
      gap: 8px;
    }}
    .qa-item {{
      background: #11151B;
      border: 1px solid var(--border);
      border-radius: 6px;
      transition: border-color 0.15s ease;
    }}
    .qa-item:hover {{
      border-color: #384354;
    }}
    .qa-item summary {{
      list-style: none;
      cursor: pointer;
      font-weight: 500;
      font-size: 0.91rem;
      padding: 12px 14px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      color: var(--text);
    }}
    .qa-item summary::-webkit-details-marker {{
      display: none;
    }}
    .qa-item summary::after {{
      content: "+";
      font-family: var(--font-mono);
      font-size: 1.05rem;
      line-height: 1;
      color: var(--muted);
      flex-shrink: 0;
    }}
    .qa-item[open] summary::after {{
      content: "−";
      color: var(--blue);
    }}
    .qa-answer {{
      padding: 10px 14px 14px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 0.9rem;
      max-width: 68ch;
      line-height: 1.58;
    }}

    .empty-shell {{
      padding: 36px 0;
      border-bottom: 1px solid var(--border);
    }}
    .empty-shell p {{
      max-width: 68ch;
      margin: 0 0 16px;
      color: var(--muted);
    }}

    .footer-note {{
      margin-top: 36px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 0.8rem;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 10px;
    }}

    @media (max-width: 1080px) {{
      .tab-bar {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .tab-btn:not(:last-child) {{
        border-right: none;
      }}
      .tab-btn:nth-child(odd) {{
        border-right: 1px solid rgba(38, 44, 54, 0.7);
      }}
      .tab-btn:nth-child(-n+2) {{
        border-bottom: 1px solid rgba(38, 44, 54, 0.7);
      }}
      .tab-btn.is-active {{
        border-bottom: 2px solid var(--blue);
      }}
    }}

    @media (max-width: 960px) {{
      .masthead-inner {{
        grid-template-columns: 1fr;
        gap: 24px;
      }}
      .ledger-grid {{
        grid-template-columns: 1fr;
      }}
      .ledger-cell {{
        padding: 18px 0;
      }}
      .ledger-cell:not(:last-child) {{
        border-right: none;
        border-bottom: 1px solid var(--border);
      }}
      .spread-grid {{
        grid-template-columns: 1fr;
      }}
      .spread-cell:first-child {{
        padding: 20px 0;
        border-right: none;
        border-bottom: 1px solid var(--border);
      }}
      .spread-cell:last-child {{
        padding: 20px 0;
      }}
    }}

    @media (max-width: 640px) {{
      .masthead-inner,
      .nav-rail-inner,
      .page-shell {{
        padding-left: 16px;
        padding-right: 16px;
      }}
      .tab-bar {{
        grid-template-columns: 1fr;
      }}
      .tab-btn:nth-child(odd) {{
        border-right: none;
      }}
      .tab-btn {{
        border-bottom: 1px solid rgba(38, 44, 54, 0.7);
      }}
      .tab-btn.is-active {{
        border-bottom: 2px solid var(--blue);
      }}
      .lab-bench-body {{
        padding: 14px;
      }}
      .figure-card {{
        padding: 14px 16px;
      }}
    }}

    @media (prefers-reduced-motion: reduce) {{
      .tab-panel.is-active {{
        animation: none;
      }}
      .tab-btn,
      .tab-id,
      .qa-item,
      .metrics-table tbody tr,
      .kb-seg {{
        transition: none;
      }}
    }}

    /* === Visual 7-Stage Storyboard === */
    .journey-body,
    .budget-body {{
      padding: 22px 24px;
      display: grid;
      gap: 18px;
    }}
    .journey-controls {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }}
    .journey-btn-group {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .jrn-btn {{
      appearance: none;
      background: #191F28;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 9px 14px;
      font-family: var(--font-mono);
      font-size: 0.78rem;
      font-weight: 500;
      cursor: pointer;
      transition: border-color 0.15s ease, background 0.15s ease;
    }}
    .jrn-btn:hover {{
      border-color: var(--blue);
      background: #202733;
    }}
    .jrn-btn-primary {{
      background: var(--blue);
      color: #0B0E12;
      border-color: var(--blue);
      font-weight: 600;
    }}
    .jrn-btn-primary:hover {{
      background: #79B8FF;
      border-color: #79B8FF;
    }}
    .jrn-btn-link {{
      border-color: rgba(91, 164, 245, 0.45);
      color: #79B8FF;
    }}
    .jrn-toggle {{
      display: inline-flex;
      align-items: center;
      gap: 10px;
      padding: 9px 14px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #0F1318;
      font-size: 0.78rem;
      cursor: pointer;
    }}
    .jrn-toggle input {{
      accent-color: var(--red);
      width: 15px;
      height: 15px;
    }}
    .jrn-toggle.is-eve {{
      border-color: rgba(244, 135, 129, 0.55);
      color: #F48781;
      background: rgba(229, 83, 75, 0.1);
    }}
    .journey-track {{
      display: grid;
      grid-template-columns: repeat(7, minmax(0, 1fr));
      gap: 8px;
    }}
    .jrn-node {{
      appearance: none;
      text-align: left;
      background: #0E1217;
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 12px 12px;
      color: var(--muted);
      cursor: pointer;
      display: grid;
      gap: 4px;
      transition: border-color 0.15s ease, background 0.15s ease;
    }}
    .jrn-node:hover {{
      border-color: #3A4658;
      color: var(--text);
    }}
    .jrn-node.is-visited {{
      border-color: rgba(76, 212, 98, 0.35);
    }}
    .jrn-node.is-current {{
      background: #171E28;
      border-color: var(--blue);
      color: var(--text);
    }}
    .jrn-node.is-alert {{
      border-color: rgba(244, 135, 129, 0.65);
      background: rgba(229, 83, 75, 0.12);
    }}
    .jrn-step {{
      font-size: 0.72rem;
      color: #79B8FF;
    }}
    .jrn-name {{
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--text);
    }}
    .jrn-sub {{
      font-size: 0.78rem;
      color: var(--muted);
    }}
    .journey-theater {{
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 20px;
      align-items: stretch;
      padding-top: 6px;
    }}
    .journey-visual {{
      background: #0B0E12;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 20px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      min-height: 240px;
    }}
    .jrn-diagram {{
      display: grid;
      gap: 14px;
    }}
    .jrn-diagram-row {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }}
    .jrn-actor {{
      padding: 12px 14px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #131820;
      min-width: 130px;
      flex: 1;
    }}
    .jrn-actor-role {{
      font-size: 0.72rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }}
    .jrn-actor-val {{
      margin-top: 4px;
      font-size: 0.92rem;
      font-weight: 600;
      color: var(--text);
    }}
    .jrn-photon-strip {{
      display: grid;
      grid-template-columns: repeat(8, minmax(0, 1fr));
      gap: 6px;
    }}
    .jrn-photon {{
      padding: 10px 6px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #12171F;
      text-align: center;
      font-family: var(--font-mono);
      font-size: 0.76rem;
    }}
    .jrn-photon.is-keep {{
      border-color: rgba(76, 212, 98, 0.55);
      background: rgba(63, 185, 80, 0.12);
      color: #4CD462;
    }}
    .jrn-photon.is-drop {{
      opacity: 0.52;
      color: var(--muted);
    }}
    .jrn-photon.is-err {{
      border-color: rgba(244, 135, 129, 0.65);
      background: rgba(229, 83, 75, 0.16);
      color: #F48781;
    }}
    .journey-narrator {{
      background: #10141A;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 20px 22px;
      display: grid;
      gap: 12px;
      align-content: start;
    }}
    .jrn-stage-meta {{
      font-size: 0.78rem;
      color: #79B8FF;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .jrn-stage-title {{
      margin: 0;
      font-family: var(--font-serif);
      font-size: 1.65rem;
      font-weight: 400;
      line-height: 1.15;
    }}
    .jrn-plain {{
      margin: 0;
      color: var(--text);
      font-size: 0.94rem;
      max-width: 62ch;
    }}
    .jrn-impact {{
      padding-top: 12px;
      border-top: 1px solid var(--border);
    }}
    .jrn-impact p {{
      margin: 0;
      color: var(--muted);
      font-size: 0.88rem;
    }}
    .jrn-actions {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      padding-top: 6px;
    }}

    /* === Live "Why 11%?" Key-Budget Bar === */
    .budget-status-pill {{
      font-size: 0.76rem;
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid rgba(76, 212, 98, 0.45);
      color: #4CD462;
      background: rgba(63, 185, 80, 0.12);
    }}
    .budget-status-pill.is-abort {{
      border-color: rgba(244, 135, 129, 0.5);
      color: #F48781;
      background: rgba(229, 83, 75, 0.14);
    }}
    .budget-header-grid {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 16px;
    }}
    .budget-title {{
      margin: 0 0 6px;
      font-family: var(--font-serif);
      font-size: 1.55rem;
      font-weight: 400;
    }}
    .budget-lead {{
      margin: 0;
      color: var(--muted);
      font-size: 0.92rem;
      max-width: 68ch;
    }}
    .budget-presets {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .kb-preset {{
      appearance: none;
      background: #171D26;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px 12px;
      font-family: var(--font-mono);
      font-size: 0.76rem;
      cursor: pointer;
    }}
    .kb-preset:hover,
    .kb-preset.is-active {{
      border-color: var(--blue);
      color: #79B8FF;
    }}
    .budget-slider-row {{
      display: grid;
      gap: 8px;
    }}
    .budget-slider-row input[type=range] {{
      width: 100%;
      accent-color: var(--blue);
      cursor: pointer;
    }}
    .budget-ticks {{
      display: flex;
      justify-content: space-between;
      font-size: 0.78rem;
      color: var(--muted);
    }}
    .tick-cutoff {{
      color: #F48781;
      font-weight: 600;
    }}
    .kb-bar-wrap {{
      padding: 12px 14px;
      background: #0B0E12;
      border: 1px solid var(--border);
      border-radius: 8px;
    }}
    .kb-bar {{
      display: flex;
      width: 100%;
      min-height: 44px;
      border-radius: 6px;
      overflow: hidden;
      background: transparent;
    }}
    .kb-seg {{
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 10px 10px;
      font-size: 0.78rem;
      font-weight: 600;
      white-space: nowrap;
      overflow: hidden;
      transition: width 0.2s cubic-bezier(0.16, 1, 0.3, 1);
    }}
    .kb-ec {{
      background: #D99F2B;
      color: #0B0E12;
    }}
    .kb-pa {{
      background: #B8322A;
      color: #FFFFFF;
    }}
    .kb-sk {{
      background: #36A647;
      color: #0B0E12;
    }}
    .kb-cards {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }}
    .kb-metric {{
      background: #0F1318;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .kb-metric-label {{
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.75rem;
      color: var(--muted);
    }}
    .kb-swatch {{
      width: 9px;
      height: 9px;
      border-radius: 2px;
      flex-shrink: 0;
    }}
    .kb-sw-ec {{ background: #D99F2B; }}
    .kb-sw-pa {{ background: #DC4C44; }}
    .kb-sw-sk {{ background: #36A647; }}
    .kb-metric-val {{
      font-size: 1.5rem;
      font-weight: 600;
      margin: 6px 0 4px;
      color: var(--text);
    }}
    .kb-metric-desc {{
      font-size: 0.84rem;
      color: var(--muted);
    }}

    /* === Slide-Over Glossary & Formulas Drawer === */
    .drawer-backdrop[hidden],
    .glossary-drawer[hidden] {{
      display: none;
    }}
    .drawer-backdrop {{
      position: fixed;
      inset: 0;
      background: rgba(5, 7, 10, 0.72);
      z-index: 90;
    }}
    .glossary-drawer {{
      position: fixed;
      top: 0;
      right: 0;
      bottom: 0;
      width: min(500px, 94vw);
      background: #10141A;
      border-left: 1px solid var(--border);
      z-index: 100;
      display: flex;
      flex-direction: column;
      box-shadow: -16px 0 42px rgba(0, 0, 0, 0.55);
    }}
    .drawer-head {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 12px;
      padding: 20px 22px 16px;
      border-bottom: 1px solid var(--border);
      background: #0B0E12;
    }}
    .drawer-title {{
      margin: 0;
      font-family: var(--font-serif);
      font-size: 1.6rem;
      font-weight: 400;
    }}
    .drawer-sub {{
      margin: 4px 0 0;
      font-size: 0.76rem;
      color: var(--muted);
    }}
    .drawer-close {{
      appearance: none;
      background: #181E27;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 0.76rem;
      cursor: pointer;
    }}
    .drawer-close:hover {{
      border-color: var(--blue);
    }}
    .drawer-tabs {{
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      border-bottom: 1px solid var(--border);
      background: #0D1117;
    }}
    .drawer-tab {{
      appearance: none;
      background: transparent;
      color: var(--muted);
      border: none;
      border-bottom: 2px solid transparent;
      padding: 12px 16px;
      font-family: var(--font-mono);
      font-size: 0.78rem;
      cursor: pointer;
    }}
    .drawer-tab.is-active {{
      color: var(--text);
      border-bottom-color: var(--blue);
      background: #131820;
    }}
    .drawer-body {{
      padding: 18px 22px 28px;
      overflow-y: auto;
      display: grid;
      gap: 12px;
      align-content: start;
    }}
    .drawer-pane[hidden] {{
      display: none;
    }}
    .g-item {{
      background: #151A22;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .g-top {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      margin-bottom: 6px;
    }}
    .g-item h3 {{
      margin: 0;
      font-size: 0.94rem;
      font-weight: 600;
      color: var(--text);
    }}
    .g-formula {{
      font-size: 0.78rem;
      color: #79B8FF;
      background: rgba(91, 164, 245, 0.12);
      padding: 2px 8px;
      border-radius: 4px;
    }}
    .g-item p {{
      margin: 6px 0 0;
      color: var(--muted);
      font-size: 0.86rem;
      line-height: 1.5;
    }}

    @media (max-width: 1080px) {{
      .nav-rail-inner {{
        grid-template-columns: 1fr;
      }}
      .tab-bar {{
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }}
      .journey-track {{
        grid-template-columns: repeat(4, minmax(0, 1fr));
      }}
      .journey-theater {{
        grid-template-columns: 1fr;
      }}
      .kb-cards {{
        grid-template-columns: 1fr;
      }}
    }}
    @media (max-width: 640px) {{
      .journey-track {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .jrn-photon-strip {{
        grid-template-columns: repeat(4, minmax(0, 1fr));
      }}
    }}
  </style>
</head>
<body>
  <header class="masthead">
    <div class="masthead-inner">
      <div class="masthead-lead">
        <h1 class="brand-title">TwinGuard QKD</h1>
        <p class="brand-subtitle">
          Quantum-Safe Spatial Digital Twin Telemetry (Offshore Rig A &rarr; Coastal Relay R1 &rarr; Chennai Command B) &amp; Corporate GET Upskilling Lab
        </p>
        <div class="badge-row">
          <span class="header-badge"><span class="status-dot dot-blue"></span>Qiskit Statevector Verified</span>
          <span class="header-badge"><span class="status-dot dot-amber"></span>Shor-Preskill 11% Guard</span>
          <span class="header-badge"><span class="status-dot dot-green"></span>NIST ML-DSA Classical Auth</span>
          <span class="header-badge"><span class="status-dot dot-green"></span>Offline-Ready</span>
        </div>
      </div>

      <aside class="spec-ledger" aria-label="System Specification Ledger">
        <div class="spec-cell">
          <div class="spec-key">PROTOCOL SUITE</div>
          <div class="spec-val">BB84 &middot; B92 &middot; E91 &middot; QRNG</div>
        </div>
        <div class="spec-cell">
          <div class="spec-key">ABORT CUTOFFS</div>
          <div class="spec-val">QBER &gt; 11.0% &middot; |S| &le; 2.0</div>
        </div>
        <div class="spec-cell">
          <div class="spec-key">LINK TOPOLOGY</div>
          <div class="spec-val">RIG-OH2 &rarr; R1 &rarr; CHENNAI</div>
        </div>
        <div class="spec-cell">
          <div class="spec-key">VERIFICATION</div>
          <div class="spec-val">16/16 Pytest &middot; Offline</div>
        </div>
      </aside>
    </div>
  </header>

  {nav_rail}

  <div class="page-shell">
    <main>
      {main_content}
    </main>

    <footer class="footer-note mono">
      <span>VIT Chennai Quantum-Learn-A-Thon Round 2 · Intrino TwinGuard</span>
      <span>Qiskit {html.escape(qiskit.__version__)} · NumPy {html.escape(np.__version__)} · Plotly {html.escape(plotly.__version__)}</span>
    </footer>
  </div>

  {glossary_drawer}

  <script>
    (function () {{
      const tabs = Array.from(document.querySelectorAll('.tab-btn'));
      const panels = Array.from(document.querySelectorAll('.tab-panel'));

      function resizeVisiblePlots(scope) {{
        if (!window.Plotly) return;
        const root = scope || document.querySelector('.tab-panel.is-active') || document;
        requestAnimationFrame(() => {{
          root.querySelectorAll('.js-plotly-plot').forEach((el) => {{
            try {{ window.Plotly.Plots.resize(el); }} catch (_e) {{}}
          }});
        }});
      }}

      function activateTab(btn) {{
        if (!btn) return;
        const targetId = btn.getAttribute('data-target');
        tabs.forEach((t) => {{
          const active = t === btn;
          t.classList.toggle('is-active', active);
          t.setAttribute('aria-selected', active ? 'true' : 'false');
        }});
        panels.forEach((panel) => {{
          const isTarget = panel.id === targetId;
          panel.classList.toggle('is-active', isTarget);
          panel.hidden = !isTarget;
          if (isTarget) resizeVisiblePlots(panel);
        }});
      }}

      function activateById(tabId) {{
        const btn = document.getElementById(tabId);
        if (btn) {{
          activateTab(btn);
          window.scrollTo({{ top: 0, behavior: 'smooth' }});
        }}
      }}

      tabs.forEach((btn) => {{
        btn.addEventListener('click', () => activateTab(btn));
      }});

      // === Glossary Slide-Over Drawer ===
      const drawer = document.getElementById('glossary-drawer');
      const backdrop = document.getElementById('glossary-backdrop');
      const openBtn = document.getElementById('nav-glossary-btn');
      const openBtnAlt = document.getElementById('jrn-open-glossary');
      const closeBtn = document.getElementById('glossary-close');

      function setDrawer(open) {{
        if (!drawer || !backdrop) return;
        drawer.hidden = !open;
        backdrop.hidden = !open;
        if (open && closeBtn) closeBtn.focus();
      }}
      if (openBtn) openBtn.addEventListener('click', () => setDrawer(true));
      if (openBtnAlt) openBtnAlt.addEventListener('click', () => setDrawer(true));
      if (closeBtn) closeBtn.addEventListener('click', () => setDrawer(false));
      if (backdrop) backdrop.addEventListener('click', () => setDrawer(false));

      document.querySelectorAll('.drawer-tab').forEach((dt) => {{
        dt.addEventListener('click', () => {{
          const target = dt.getAttribute('data-dtab');
          document.querySelectorAll('.drawer-tab').forEach((b) => b.classList.toggle('is-active', b === dt));
          document.querySelectorAll('.drawer-pane').forEach((p) => {{
            const show = p.id === target;
            p.hidden = !show;
            p.classList.toggle('is-active', show);
          }});
        }});
      }});

      document.addEventListener('keydown', (e) => {{
        if (e.key === 'Escape' && drawer && !drawer.hidden) {{
          setDrawer(false);
          return;
        }}
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        const target = e.target;
        if (target && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/i.test(target.tagName))) {{
          return;
        }}
        if (e.key === '?') {{
          e.preventDefault();
          setDrawer(drawer ? drawer.hidden : true);
          return;
        }}
        if (e.key >= '0' && e.key <= '4') {{
          const idx = Number(e.key);
          if (tabs[idx]) {{
            e.preventDefault();
            activateTab(tabs[idx]);
          }}
        }}
      }});

      // === 7-Stage Visual Storyboard ===
      const sampleBits = [0, 1, 1, 0, 1, 0, 0, 1];
      const aliceBases = ['+', '×', '+', '+', '×', '+', '×', '×'];
      const bobBases = ['+', '+', '+', '×', '×', '+', '+', '×'];
      const states = ['|0>', '|->', '|1>', '|0>', '|->', '|0>', '|+>', '|->'];
      let currentStage = 0;
      let eveOn = false;
      let playTimer = null;

      const stageData = [
        {{
          meta: 'STAGE 01 OF 07 · OFFSHORE RIG RIG-OH2',
          title: 'Alice Generates Quantum Randomness & Encodes Single Photons',
          plain: 'Alice flips a quantum coin (Hadamard QRNG) to generate random 0/1 bits and randomly picks a + or × filter for each photon before launching it down the subsea fiber.',
          impact: 'If Alice used a predictable classical random generator instead of QRNG, an attacker could guess her filters and read the key silently at 0% error.',
          jumpTab: 'tab-03',
          jumpLabel: 'Inspect QRNG & Entropy Lab (Module 03) →',
          render: () => `
            <div class="jrn-diagram">
              <div class="jrn-diagram-row">
                <div class="jrn-actor"><div class="jrn-actor-role">Source</div><div class="jrn-actor-val">Offshore Rig RIG-OH2</div></div>
                <div class="jrn-actor"><div class="jrn-actor-role">Entropy</div><div class="jrn-actor-val">Qiskit H|0&gt; QRNG (H4 &gt; 0.99)</div></div>
              </div>
              <div class="jrn-photon-strip">
                ${{sampleBits.map((b, i) => `<div class="jrn-photon"><div>bit ${{b}}</div><div style="color:#79B8FF">${{aliceBases[i]}}</div><div>${{states[i]}}</div></div>`).join('')}}
              </div>
            </div>`
        }},
        {{
          meta: 'STAGE 02 OF 07 · 65 KM SUBSEA OPTICAL FIBER',
          title: 'Photons Travel Through the Quantum Channel (Watch Eve)',
          plain: () => eveOn
            ? 'EVE INTERCEPT ACTIVE: Eve taps the subsea fiber, guesses a random filter (+ or ×), measures the photon, and resends a replacement. Whenever Eve guesses wrong (50% of the time), she irreversibly alters the quantum state!'
            : 'Clean Channel: Single photons glide down the 65 km subsea optical fiber toward Coastal Relay R1 with only ~2% natural optical attenuation noise and zero eavesdropping.',
          impact: 'Unlike classical internet cables where traffic can be silently copied, the quantum no-cloning theorem guarantees Eve cannot copy unknown photons without leaving statistical fingerprints.',
          jumpTab: 'tab-02',
          jumpLabel: 'Inspect Noise vs. Eve Lab (Module 02) →',
          render: () => `
            <div class="jrn-diagram">
              <div class="jrn-diagram-row">
                <div class="jrn-actor"><div class="jrn-actor-role">Transmitter</div><div class="jrn-actor-val">Alice (RIG-OH2)</div></div>
                <div class="jrn-actor" style="${{eveOn ? 'border-color:#F48781;background:rgba(229,83,75,0.14);' : 'border-color:#4CD462;'}}">
                  <div class="jrn-actor-role">Subsea Channel</div>
                  <div class="jrn-actor-val" style="color:${{eveOn ? '#F48781' : '#4CD462'}}">${{eveOn ? 'EVE TAPPING FIBER!' : 'CLEAN QUANTUM LINK'}}</div>
                </div>
                <div class="jrn-actor"><div class="jrn-actor-role">Receiver</div><div class="jrn-actor-val">Bob (Relay R1)</div></div>
              </div>
              <div class="jrn-photon-strip">
                ${{states.map((s, i) => `<div class="jrn-photon ${{eveOn && (i % 3 === 1) ? 'is-err' : ''}}"><div>#${{i+1}}</div><div>${{s}}</div><div>${{eveOn && (i % 3 === 1) ? 'DISTURBED' : 'OK'}}</div></div>`).join('')}}
              </div>
            </div>`
        }},
        {{
          meta: 'STAGE 03 OF 07 · COASTAL RELAY HUB R1-ENNORE',
          title: 'Bob Independently Chooses Random Filters & Measures',
          plain: 'Bob does not know which filter (+ or ×) Alice used. He picks his own random filter for each incoming photon and records a 0 or 1 detection.',
          impact: 'Whenever Bob happens to pick the same filter as Alice (~50% of photons), quantum mechanics guarantees a matching bit on a clean link.',
          jumpTab: 'tab-01',
          jumpLabel: 'Open BB84 Photon Bench (Module 01) →',
          render: () => `
            <div class="jrn-diagram">
              <div class="jrn-diagram-row">
                <div class="jrn-actor"><div class="jrn-actor-role">Bob's Detector</div><div class="jrn-actor-val">Random + / × Analyzer</div></div>
                <div class="jrn-actor"><div class="jrn-actor-role">Matching Rate</div><div class="jrn-actor-val">5 of 8 Photons Matched</div></div>
              </div>
              <div class="jrn-photon-strip">
                ${{bobBases.map((b, i) => `<div class="jrn-photon"><div>Alice ${{aliceBases[i]}}</div><div style="color:#F0BE52">Bob ${{b}}</div><div>${{aliceBases[i] === b ? 'SAME' : 'DIFF'}}</div></div>`).join('')}}
              </div>
            </div>`
        }},
        {{
          meta: 'STAGE 04 OF 07 · CLASSICAL PUBLIC CHANNEL (NIST ML-DSA)',
          title: 'Authenticated Basis Comparison (Zero Secret Bits Shared)',
          plain: 'Over a normal network, Alice and Bob share ONLY their list of filter shapes (+ or ×) — never the 0/1 bit values. Every message is signed using Round 1 NIST ML-DSA post-quantum signatures.',
          impact: 'Without classical authentication, an attacker could stand in the middle and impersonate both ends. Round 1 PQC protects identity while Round 2 QKD distributes keys.',
          jumpTab: 'tab-04',
          jumpLabel: 'See PQC + QKD Bridge (Module 04) →',
          render: () => `
            <div class="jrn-diagram">
              <div class="jrn-diagram-row">
                <div class="jrn-actor"><div class="jrn-actor-role">Public Exchange</div><div class="jrn-actor-val">Filter Shapes Only (+ / ×)</div></div>
                <div class="jrn-actor" style="border-color:rgba(76,212,98,0.5);"><div class="jrn-actor-role">Round 1 PQC Auth</div><div class="jrn-actor-val" style="color:#4CD462">NIST ML-DSA Signature Valid</div></div>
              </div>
              <div class="jrn-photon-strip">
                ${{aliceBases.map((a, i) => `<div class="jrn-photon ${{a === bobBases[i] ? 'is-keep' : 'is-drop'}}"><div>A:${{a}} B:${{bobBases[i]}}</div><div>${{a === bobBases[i] ? 'MATCH' : 'MISS'}}</div></div>`).join('')}}
              </div>
            </div>`
        }},
        {{
          meta: 'STAGE 05 OF 07 · SIFTED KEY DISTILLATION',
          title: 'Key Sifting Keeps Matching Bases (~50% Efficiency)',
          plain: 'Alice and Bob discard every photon where their filters disagreed (gray) and keep only the matching positions (green) as their raw sifted key.',
          impact: 'BB84 keeps ~50% of raw photons, B92 keeps ~25% using simpler 2-state optics for edge buoys, and E91 keeps ~22.2% while certifying entanglement.',
          jumpTab: 'tab-01',
          jumpLabel: 'Test Sifting Efficiency (Module 01) →',
          render: () => `
            <div class="jrn-diagram">
              <div class="jrn-diagram-row">
                <div class="jrn-actor"><div class="jrn-actor-role">Kept Sifted Key</div><div class="jrn-actor-val" style="color:#4CD462">0 1 1 0 1 (5 bits kept)</div></div>
                <div class="jrn-actor"><div class="jrn-actor-role">Discarded</div><div class="jrn-actor-val">3 Mismatched Positions</div></div>
              </div>
              <div class="jrn-photon-strip">
                ${{sampleBits.map((b, i) => {{
                  const match = aliceBases[i] === bobBases[i];
                  return `<div class="jrn-photon ${{match ? 'is-keep' : 'is-drop'}}"><div>bit ${{match ? b : '×'}}</div><div>${{match ? 'KEEP' : 'DROP'}}</div></div>`;
                }}).join('')}}
              </div>
            </div>`
        }},
        {{
          meta: 'STAGE 06 OF 07 · SHOR-PRESKILL 11% SECURITY GATE',
          title: 'QBER Security Audit Decides: Approve Key or Abort',
          plain: () => eveOn
            ? 'EAVESDROPPING DETECTED: Sampled QBER spiked to ~25.0% — far above the 11.0% Shor-Preskill ceiling. TwinGuard immediately zeroizes the key and halts transmission!'
            : 'CHANNEL VERIFIED: Sampled QBER is 2.1% (normal subsea fiber noise, safely below 11.0%). Error correction + privacy amplification leave ~68% usable secret key.',
          impact: 'Slide the "Why 11%?" Key-Budget Bar directly below this box to watch the exact math behind this automatic abort gate.',
          jumpTab: 'tab-02',
          jumpLabel: 'Explore 35-Trial Monte Carlo QBER (Module 02) →',
          render: () => `
            <div class="jrn-diagram">
              <div class="jrn-diagram-row">
                <div class="jrn-actor" style="border-color:${{eveOn ? '#F48781' : '#4CD462'}};">
                  <div class="jrn-actor-role">Observed QBER</div>
                  <div class="jrn-actor-val" style="color:${{eveOn ? '#F48781' : '#4CD462'}}">${{eveOn ? '25.0% (> 11% LIMIT)' : '2.1% (SAFE < 11%)'}}</div>
                </div>
                <div class="jrn-actor" style="border-color:${{eveOn ? '#F48781' : '#4CD462'}};">
                  <div class="jrn-actor-role">Automated Gate Decision</div>
                  <div class="jrn-actor-val" style="color:${{eveOn ? '#F48781' : '#4CD462'}}">${{eveOn ? 'KEY ABORT · ZEROIZED' : 'APPROVE SECRET KEY'}}</div>
                </div>
              </div>
            </div>`
        }},
        {{
          meta: 'STAGE 07 OF 07 · TWINGUARD OFFSHORE-TO-CHENNAI TELEMETRY',
          title: 'Trusted Relay XOR Forwarding & Live Telemetry Encryption',
          plain: () => eveOn
            ? 'LOCKDOWN ACTIVE: Because Stage 06 aborted the compromised Hop 1 key, zero offshore sensor telemetry is encrypted or leaked over the compromised link.'
            : 'Relay R1 forwards P_relay = K1 ⊕ K2 to Chennai Command (Node B), which recovers K1 and decrypts live rig telemetry ("RIG-OH2 | PRESSURE:94.2BAR | ZONE-3 CLEAR") losslessly!',
          impact: 'Shows the complete real-world Intrino digital twin workflow — including honest demonstration of why Relay R1 must remain physically hardened.',
          jumpTab: 'tab-04',
          jumpLabel: 'Launch Live TwinGuard Console (Module 04) →',
          render: () => `
            <div class="jrn-diagram">
              <div class="jrn-diagram-row">
                <div class="jrn-actor"><div class="jrn-actor-role">Node A (Rig)</div><div class="jrn-actor-val">RIG-OH2 Telemetry</div></div>
                <div class="jrn-actor"><div class="jrn-actor-role">Coastal Relay R1</div><div class="jrn-actor-val">${{eveOn ? 'LINK LOCKED' : 'XOR P_relay = K1 ⊕ K2'}}</div></div>
                <div class="jrn-actor" style="border-color:${{eveOn ? '#F48781' : '#4CD462'}};"><div class="jrn-actor-role">Node B (Chennai)</div><div class="jrn-actor-val" style="color:${{eveOn ? '#F48781' : '#4CD462'}}">${{eveOn ? 'ABORTED SAFELY' : 'PRESSURE:94.2BAR OK'}}</div></div>
              </div>
            </div>`
        }},
      ];

      const jrnNodes = Array.from(document.querySelectorAll('.jrn-node'));
      const jrnVisual = document.getElementById('jrn-visual');
      const jrnMeta = document.getElementById('jrn-meta');
      const jrnTitle = document.getElementById('jrn-title');
      const jrnPlain = document.getElementById('jrn-plain');
      const jrnImpact = document.getElementById('jrn-impact-text');
      const jrnJump = document.getElementById('jrn-jump-btn');
      const jrnEveToggle = document.getElementById('jrn-eve-toggle');
      const jrnEveSub = document.getElementById('jrn-eve-sub');
      const jrnPlayBtn = document.getElementById('jrn-play');

      function renderStage(idx) {{
        currentStage = (idx + stageData.length) % stageData.length;
        const st = stageData[currentStage];
        jrnNodes.forEach((n, i) => {{
          n.classList.toggle('is-current', i === currentStage);
          n.classList.toggle('is-visited', i < currentStage);
          n.classList.toggle('is-alert', eveOn && (i === 1 || i === 5));
        }});
        if (jrnEveSub) jrnEveSub.textContent = eveOn ? 'EVE ACTIVE!' : 'Clean 65 km Link';
        if (jrnVisual) jrnVisual.innerHTML = st.render();
        if (jrnMeta) jrnMeta.textContent = st.meta;
        if (jrnTitle) jrnTitle.textContent = st.title;
        if (jrnPlain) jrnPlain.textContent = typeof st.plain === 'function' ? st.plain() : st.plain;
        if (jrnImpact) jrnImpact.textContent = st.impact;
        if (jrnJump) {{
          jrnJump.textContent = st.jumpLabel;
          jrnJump.onclick = () => activateById(st.jumpTab);
        }}
      }}

      jrnNodes.forEach((n) => {{
        n.addEventListener('click', () => {{
          if (playTimer) {{ clearInterval(playTimer); playTimer = null; if (jrnPlayBtn) jrnPlayBtn.textContent = 'Auto-Play All 7 Stages'; }}
          renderStage(Number(n.getAttribute('data-stage')));
        }});
      }});
      const prevBtn = document.getElementById('jrn-prev');
      const nextBtn = document.getElementById('jrn-next');
      if (prevBtn) prevBtn.addEventListener('click', () => renderStage(currentStage - 1));
      if (nextBtn) nextBtn.addEventListener('click', () => renderStage(currentStage + 1));
      if (jrnPlayBtn) {{
        jrnPlayBtn.addEventListener('click', () => {{
          if (playTimer) {{
            clearInterval(playTimer);
            playTimer = null;
            jrnPlayBtn.textContent = 'Auto-Play All 7 Stages';
          }} else {{
            jrnPlayBtn.textContent = 'Pause Storyboard';
            renderStage(currentStage === stageData.length - 1 ? 0 : currentStage + 1);
            playTimer = setInterval(() => {{
              if (currentStage >= stageData.length - 1) {{
                clearInterval(playTimer);
                playTimer = null;
                jrnPlayBtn.textContent = 'Replay All 7 Stages';
                return;
              }}
              renderStage(currentStage + 1);
            }}, 2400);
          }}
        }});
      }}
      if (jrnEveToggle) {{
        jrnEveToggle.addEventListener('change', () => {{
          eveOn = jrnEveToggle.checked;
          jrnEveToggle.parentElement.classList.toggle('is-eve', eveOn);
          renderStage(currentStage);
          if (kbSlider) {{
            kbSlider.value = eveOn ? '25.0' : '2.5';
            updateKeyBudget(parseFloat(kbSlider.value));
          }}
        }});
      }}
      renderStage(0);

      // === Live "Why 11%?" Key-Budget Bar ===
      const kbSlider = document.getElementById('kb-qber-slider');
      const kbQLabel = document.getElementById('kb-q-label');
      const kbSegEC = document.getElementById('kb-seg-ec');
      const kbSegPA = document.getElementById('kb-seg-pa');
      const kbSegSK = document.getElementById('kb-seg-sk');
      const kbTxtEC = document.getElementById('kb-txt-ec');
      const kbTxtPA = document.getElementById('kb-txt-pa');
      const kbTxtSK = document.getElementById('kb-txt-sk');
      const kbValEC = document.getElementById('kb-val-ec');
      const kbValPA = document.getElementById('kb-val-pa');
      const kbValSK = document.getElementById('kb-val-sk');
      const kbPill = document.getElementById('kb-status-pill');
      const kbVerdict = document.getElementById('kb-verdict-copy');
      const kbPresets = Array.from(document.querySelectorAll('.kb-preset'));

      function binaryEntropy(q) {{
        if (q <= 0 || q >= 1) return 0;
        return -q * Math.log2(q) - (1 - q) * Math.log2(1 - q);
      }}

      function updateKeyBudget(qPct) {{
        const q = qPct / 100.0;
        const h = binaryEntropy(q);
        const r = Math.max(0, 1 - 2 * h);
        const hPct = h * 100.0;
        const rPct = r * 100.0;
        const visEC = r > 0 ? hPct : 50.0;
        const visPA = r > 0 ? hPct : 50.0;
        const visSK = r > 0 ? rPct : 0.0;

        if (kbQLabel) kbQLabel.textContent = qPct.toFixed(1) + '%';
        if (kbSegEC) kbSegEC.style.width = visEC.toFixed(1) + '%';
        if (kbSegPA) kbSegPA.style.width = visPA.toFixed(1) + '%';
        if (kbSegSK) kbSegSK.style.width = visSK.toFixed(1) + '%';

        if (kbTxtEC) kbTxtEC.textContent = visEC >= 12 ? `EC ${{hPct.toFixed(1)}}%` : '';
        if (kbTxtPA) kbTxtPA.textContent = visPA >= 12 ? `PA ${{hPct.toFixed(1)}}%` : '';
        if (kbTxtSK) kbTxtSK.textContent = visSK >= 14 ? `Secret Key ${{rPct.toFixed(1)}}%` : '';

        if (kbValEC) kbValEC.textContent = hPct.toFixed(1) + '%';
        if (kbValPA) kbValPA.textContent = hPct.toFixed(1) + '%';
        if (kbValSK) kbValSK.textContent = rPct.toFixed(1) + '%';

        const isAbort = r <= 0.0005;
        if (kbPill) {{
          kbPill.classList.toggle('is-abort', isAbort);
          kbPill.textContent = isAbort
            ? `ABORT · 0.0% SECRET KEY (2h(Q) = ${{(2*hPct).toFixed(1)}}%)`
            : `SECURE · ${{rPct.toFixed(1)}}% USABLE SECRET KEY`;
        }}
        if (kbVerdict) {{
          kbVerdict.textContent = isAbort
            ? `Key budget exhausted! At Q = ${{qPct.toFixed(1)}}%, h(Q) = ${{h.toFixed(3)}}, so Error Correction + Privacy Amplification consume 100%+ of sifted bits → KEY ABORT.`
            : `Healthy margin: ${{rPct.toFixed(1)}}% of sifted bits survive as an information-theoretically secure session key for offshore telemetry.`;
        }}
        kbPresets.forEach((p) => {{
          p.classList.toggle('is-active', Math.abs(parseFloat(p.getAttribute('data-q')) - qPct) < 0.05);
        }});
      }}

      if (kbSlider) {{
        kbSlider.addEventListener('input', () => updateKeyBudget(parseFloat(kbSlider.value)));
        kbPresets.forEach((p) => {{
          p.addEventListener('click', () => {{
            const val = parseFloat(p.getAttribute('data-q'));
            kbSlider.value = String(val);
            updateKeyBudget(val);
          }});
        }});
        updateKeyBudget(2.5);
      }}

      window.addEventListener('load', () => resizeVisiblePlots());
      let resizeTimer = null;
      window.addEventListener('resize', () => {{
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => resizeVisiblePlots(), 120);
      }});
    }})();
  </script>
</body>
</html>
"""
    (WEBAPP_DIR / "index.html").write_text(index_html, encoding="utf-8")


def _nb_cell_markdown(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def _nb_cell_code(code: str, output_text: str, execution_count: int) -> dict[str, Any]:
    outputs = []
    if output_text:
        outputs.append(
            {
                "name": "stdout",
                "output_type": "stream",
                "text": [line + "\n" for line in output_text.splitlines()],
            }
        )
    return {
        "cell_type": "code",
        "execution_count": execution_count,
        "metadata": {},
        "outputs": outputs,
        "source": [line + "\n" for line in code.splitlines()],
    }


def _format_metrics_text(mod: dict[str, Any]) -> str:
    disc = mod["simulator_disclosure"]
    lines = [
        f"[{mod['id']}] {mod['title']} ({mod['slug']})",
        f"Disclosure: {disc['mode_label']} | {disc['simulator']} | Qiskit {disc['qiskit_version']} | NumPy {disc['numpy_version']}",
        "-" * 96,
        f"{'Metric':<34} | {'Baseline':<12} | {'Observed':<14} | {'Target':<16} | Verdict",
        "-" * 96,
    ]
    for row in mod["metrics_table"]:
        lines.append(
            f"{row['metric'][:34]:<34} | {row['baseline'][:12]:<12} | {row['observed'][:14]:<14} | {row['threshold_or_target'][:16]:<16} | {row['verdict']}"
        )
    return "\n".join(lines)


def build_notebook(modules: list[tuple[str, dict[str, Any]]]) -> None:
    """Write QKD_Prototype.ipynb (nbformat 4.5) with pre-populated verification outputs."""
    cells: list[dict[str, Any]] = []

    overview_md = """# TwinGuard QKD — Securing Multi-Site Spatial Digital Twins & Offshore Plant Telemetry

**VIT Chennai Quantum-Learn-A-Thon Round 2 Finals**

- **Operational Link:** Offshore Rig A → Coastal Relay R1 → Chennai Command Center B
- **Classical Authentication Pairing:** Round 1 NIST ML-DSA post-quantum signatures protect public classical reconciliation channels against Man-in-the-Middle attacks.
- **Pedagogical Mission:** Interactive Corporate GET (Graduate Engineer Trainee) Upskilling Lab."""
    cells.append(_nb_cell_markdown(overview_md))

    env_code = """import sys
from pathlib import Path
import numpy as np
import plotly
import pytest
import qiskit

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.module_contract import REQUIRED_KEYS, validate_module_dict

print(f"Python:  {sys.version.split()[0]}")
print(f"Qiskit:  {qiskit.__version__}")
print(f"NumPy:   {np.__version__}")
print(f"Plotly:  {plotly.__version__}")
print(f"Pytest:  {pytest.__version__}")
print(f"Contract keys: {len(REQUIRED_KEYS)}")"""
    env_out = "\n".join(
        [
            f"Python:  {sys.version.split()[0]}",
            f"Qiskit:  {qiskit.__version__}",
            f"NumPy:   {np.__version__}",
            f"Plotly:  {plotly.__version__}",
            f"Pytest:  {pytest.__version__}",
            "Contract keys: 15",
        ]
    )
    cells.append(_nb_cell_code(env_code, env_out, execution_count=1))

    if modules:
        for idx, (import_name, mod) in enumerate(modules, start=2):
            cells.append(
                _nb_cell_markdown(
                    f"## Module {mod['id']}: {mod['title']}\n\n**Objective:** {mod['objective']}"
                )
            )
            mod_code = f"""import importlib
mod = importlib.import_module("{import_name}")
data = validate_module_dict(mod.render_module())
disc = data["simulator_disclosure"]
print(f"[{{data['id']}}] {{data['title']}} ({{data['slug']}})")
print(f"Disclosure: {{disc['mode_label']}} | {{disc['simulator']}} | Qiskit {{disc['qiskit_version']}} | NumPy {{disc['numpy_version']}}")
print("-" * 96)
print(f"{{'Metric':<34}} | {{'Baseline':<12}} | {{'Observed':<14}} | {{'Target':<16}} | Verdict")
print("-" * 96)
for row in data["metrics_table"]:
    print(f"{{row['metric'][:34]:<34}} | {{row['baseline'][:12]:<12}} | {{row['observed'][:14]:<14}} | {{row['threshold_or_target'][:16]:<16}} | {{row['verdict']}}")"""
            cells.append(
                _nb_cell_code(mod_code, _format_metrics_text(mod), execution_count=idx)
            )
    else:
        placeholder_code = """from pathlib import Path
discovered = sorted((Path("src") / "modules").glob("mod0*.py"))
print(f"Discovered QKD vertical-slice modules: {len(discovered)}")"""
        cells.append(
            _nb_cell_code(
                placeholder_code,
                "Discovered QKD vertical-slice modules: 0",
                execution_count=2,
            )
        )

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": sys.version.split()[0],
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2) + "\n", encoding="utf-8")


def build_technical_report(modules: list[tuple[str, dict[str, Any]]]) -> None:
    """Auto-generate reproducible GFM TECHNICAL_REPORT.md."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# TwinGuard QKD — Technical Defense & Architecture Report",
        "",
        f"> **Auto-Generated:** {timestamp} · **Event:** VIT Chennai Quantum-Learn-A-Thon Round 2 Finals · **Discovered Modules:** {len(modules)}",
        "",
        "---",
        "",
        "## 1. Executive Problem Statement & Intrino TwinGuard Business Case",
        "",
        "Industrial offshore assets streaming high-frequency spatial digital twin telemetry (LiDAR point clouds, structural vibration twins, subsea valve states, and SCADA actuation frames) from **Offshore Rig A** through **Coastal Relay R1** to **Chennai Command Center B** face an acute **Harvest-Now, Decrypt-Later (HNDL)** threat. Classical key exchanges (RSA/ECDH) captured today over subsea fiber or coastal optical relays can be decrypted once cryptanalytically relevant quantum computers mature, exposing critical plant topology and control commands.",
        "",
        "**TwinGuard QKD** pairs **quantum-layer key distribution** (detecting physical photon interception via non-orthogonal state disturbance and Bell inequality violation) with **Round 1 NIST ML-DSA post-quantum classical authentication** (preventing classical channel Man-in-the-Middle impersonation during basis sifting and error reconciliation).",
        "",
        "Alongside operational telemetry protection, TwinGuard embeds a **Corporate GET (Graduate Engineer Trainee) Upskilling Lab** so incoming OT/cybersecurity engineers build hands-on intuition for QBER thresholds, Shor–Preskill 11% abort guards, noise-vs-eavesdropping separation, and protocol trade-offs (`BB84` vs `B92` vs `E91`).",
        "",
        "---",
        "",
        "## 2. Simulator & Version Disclosure Matrix",
        "",
        "| Scope | Mode Label | Backend / Runtime | Qiskit | NumPy | Plotly |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| Assembler Baseline | Runtime Environment | Python {sys.version.split()[0]} / pytest {pytest.__version__} | {qiskit.__version__} | {np.__version__} | {plotly.__version__} |",
    ]

    for _, mod in modules:
        d = mod["simulator_disclosure"]
        lines.append(
            f"| Module {mod['id']} (`{mod['slug']}`) | {d['mode_label']} | {d['simulator']} | {d['qiskit_version']} | {d['numpy_version']} | {plotly.__version__} |"
        )

    lines.extend(["", "---", "", "## 3. Vertical-Slice Lab Modules (`01`..`04`)", ""])

    if not modules:
        lines.append(
            "_No `src/modules/mod0*.py` modules registered yet. Phase 0 bootstrap is active; re-run `python scripts/assemble_app.py` once modules `01`..`04` are added._"
        )
        lines.append("")
    else:
        for _, mod in modules:
            d = mod["simulator_disclosure"]
            lines.extend(
                [
                    f"### Module {mod['id']}: {mod['title']} (`{mod['slug']}`)",
                    "",
                    f"- **Disclosure:** {d['mode_label']} — `{d['simulator']}` (Qiskit `{d['qiskit_version']}`, NumPy `{d['numpy_version']}`)",
                    f"- **Objective:** {mod['objective']}",
                    f"- **Prerequisites:** {'; '.join(mod['prerequisites'])}",
                    f"- **Expected Learning Outcome:** {mod['learning_outcome']}",
                    "",
                    "#### Quantitative Verification Metrics",
                    "",
                    "| Metric | Baseline | Observed | Threshold / Target | Verdict |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for row in mod["metrics_table"]:
                lines.append(
                    f"| {row['metric']} | {row['baseline']} | {row['observed']} | {row['threshold_or_target']} | **{row['verdict']}** |"
                )
            lines.extend(["", "#### Simulation Assumptions", ""])
            for item in mod["assumptions"]:
                lines.append(f"- {item}")
            lines.extend(["", "#### Interpretation Guide", "", mod["interpretation_guide"], ""])
            lines.extend(["#### GET Observation Questions & Answers", ""])
            for idx, qa in enumerate(mod["observation_questions"], start=1):
                lines.append(f"{idx}. **Q:** {qa['q']}")
                lines.append(f"   **A:** {qa['a']}")
            lines.extend(["", "#### Hardware & Model Limitations", ""])
            for item in mod["limitations"]:
                lines.append(f"- {item}")
            lines.extend(["", "#### Conclusion", "", mod["conclusion"], "", "---", ""])

    lines.extend(
        [
            "## 4. Comparative Protocol Matrix & Noise vs. Eavesdropping Separation",
            "",
            "| Protocol | Quantum Resource | Sifting Efficiency (Ideal) | Security Principle | TwinGuard Role |",
            "| --- | --- | --- | --- | --- |",
            "| **BB84** | 4 states in 2 conjugate bases ($Z, X$) | ~50% | Non-orthogonal basis disturbance + Shor–Preskill $11\\%$ QBER bound | Primary high-rate key link (Offshore Rig A ↔ Relay R1) |",
            "| **B92** | 2 non-orthogonal states ($\\|0\\rangle, \\|+\\rangle$) | ~25% | Unambiguous state discrimination trade-off; minimal transmitter optics | Lightweight constrained subsea/edge sensor telemetry |",
            "| **E91** | Bell-state entangled pairs ($\\|\\Phi^+\\rangle$) | Variable + CHSH test | Monogamy of entanglement & Bell–CHSH inequality ($\\|S\\| > 2$, ideal $2\\sqrt{2} \\approx 2.828$) | Device-independent integrity audit across Coastal Relay R1 |",
            "",
            "### Noise vs. Eavesdropping Separation Summary",
            "",
            "- **Physical Channel Noise (Depolarizing / Attenuation):** Raises baseline QBER gradually with fiber distance or thermal drift, reducing net secret key rate $R = \\max(0, 1 - 2H_2(\\text{QBER}))$ while preserving expected CHSH/basis symmetry until SNR collapse.",
            "- **Active Intercept–Resend Eavesdropping (Eve):** Introduces an irreducible $25\\%$ error signature in matched BB84 bases ($p_{\\text{intercept}} \\times 0.25$), tripping the **Shor–Preskill $11\\%$ QBER abort guard** and collapsing E91 CHSH correlation $|S|$ toward or below the classical Bell bound ($|S| \\le 2$).",
            "- **Classical Authentication Boundary:** All sifting announcements and QBER estimates are authenticated with **NIST ML-DSA**, preventing Eve from spoofing Alice or Bob on the classical fiber/RF side-channel.",
            "",
            "---",
            "",
            "## 5. Engineering & AI Verification Architecture (Jury Technical Defense)",
            "",
            "1. **Immutable Vertical-Slice Contract (`src/module_contract.py`):** Every lab module `mod01`..`mod04` must return an exact 15-key dictionary validated at assembly and test time by `validate_module_dict()`. Schema drift or missing pedagogy/disclosure fields fail fast before rendering.",
            "2. **Deterministic Seeded Qiskit Statevector Physics:** Core quantum circuits run on Qiskit's exact `Statevector` simulator with explicit PRNG seeds, ensuring reproducible QBER, sifting ratios, and CHSH $S$-values across local laptops, CI, and jury demonstrations.",
            "3. **Elimination of AI Integration Drift:** Parallel module development is decoupled behind `src/module_contract.py` and `src/shared_theme.py`, and compiled deterministically by `scripts/assemble_app.py` into a single offline-ready `webapp/index.html` (+ local `webapp/plotly.min.js`), `QKD_Prototype.ipynb`, and `TECHNICAL_REPORT.md`.",
            "4. **Strict Separation of Physics from UI Analogies:** Every module surfaces an explicit `simulator_disclosure` banner, `assumptions`, and `limitations` list so GET trainees and technical judges clearly distinguish ideal statevector quantum mechanics from offshore SCADA/digital-twin operational analogies and real-world photonic hardware constraints (e.g., PNS attacks, detector dead-time).",
            "",
        ]
    )

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    modules = discover_modules()
    build_webapp(modules)
    build_notebook(modules)
    build_technical_report(modules)
    print(
        f"Assembled {len(modules)} module(s) -> "
        f"{WEBAPP_DIR / 'index.html'}, {WEBAPP_DIR / 'plotly.min.js'}, "
        f"{NOTEBOOK_PATH.name}, {REPORT_PATH.name}"
    )


if __name__ == "__main__":
    main()
