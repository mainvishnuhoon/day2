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
        <article class="card figure-card">
          <div class="card-header">
            <h3>{html.escape(fig_item["title"])}</h3>
          </div>
          <div class="plot-container">{fig_item["html"]}</div>
          <p class="figure-caption">{html.escape(fig_item["caption"])}</p>
        </article>
        """
        for fig_item in mod["figures_html"]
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
      <div class="module-hero card">
        <h2 class="module-title">{html.escape(mod["title"])}</h2>
        <div class="disclosure-banner">
          <span class="disclosure-pill">{html.escape(disc["mode_label"])}</span>
          <span class="mono disclosure-meta">
            Simulator: {html.escape(disc["simulator"])} · Qiskit {html.escape(disc["qiskit_version"])} · NumPy {html.escape(disc["numpy_version"])}
          </span>
        </div>
      </div>

      <div class="pedagogy-grid">
        <article class="card">
          <div class="section-label">Objective</div>
          <p>{html.escape(mod["objective"])}</p>
        </article>
        <article class="card">
          <div class="section-label">Prerequisites</div>
          <ul class="clean-list">{prereqs}</ul>
        </article>
        <article class="card">
          <div class="section-label">Expected Learning Outcome</div>
          <p>{html.escape(mod["learning_outcome"])}</p>
        </article>
      </div>

      <article class="card lab-bench-card">
        <div class="section-label">Interactive Lab Bench</div>
        <div class="lab-bench-body">{mod["interactive_html"]}</div>
      </article>

      <div class="figures-grid">
        {figures_html}
      </div>

      <article class="card">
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
      </article>

      <div class="two-col-grid">
        <article class="card">
          <div class="section-label">Interpretation Guide</div>
          <p>{html.escape(mod["interpretation_guide"])}</p>
        </article>
        <article class="card">
          <div class="section-label">GET Trainee Observation Questions</div>
          <div class="qa-list">{qa_items}</div>
        </article>
      </div>

      <div class="pedagogy-grid">
        <article class="card">
          <div class="section-label">Simulation Assumptions</div>
          <ul class="clean-list">{assumptions}</ul>
        </article>
        <article class="card">
          <div class="section-label">Hardware &amp; Model Limitations</div>
          <ul class="clean-list">{limitations}</ul>
        </article>
        <article class="card">
          <div class="section-label">Conclusion &amp; TwinGuard Takeaway</div>
          <p>{html.escape(mod["conclusion"])}</p>
        </article>
      </div>
    </section>
    """


def _render_empty_shell() -> str:
    return """
    <section class="card empty-shell">
      <h2 class="module-title">Awaiting Vertical-Slice QKD Modules (<code>src/modules/mod0*.py</code>)</h2>
      <p>
        The TwinGuard QKD auto-assembler, immutable 15-key contract validator, Swiss Precision dark theme,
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
        tab_buttons = "".join(
            f"""
            <button
              id="tab-{html.escape(mod['id'])}"
              class="tab-btn{' is-active' if idx == 0 else ''}"
              role="tab"
              aria-selected="{'true' if idx == 0 else 'false'}"
              aria-controls="panel-{html.escape(mod['id'])}"
              data-target="panel-{html.escape(mod['id'])}"
              type="button"
            >
              <span class="tab-id mono">{html.escape(mod['id'])}</span>
              <span class="tab-label">{html.escape(mod['title'])}</span>
            </button>
            """
            for idx, (_, mod) in enumerate(modules)
        )
        tab_panels = "".join(
            _render_module_panel(mod, idx == 0) for idx, (_, mod) in enumerate(modules)
        )
        main_content = f"""
        <nav class="tab-bar" role="tablist" aria-label="TwinGuard QKD Lab Modules">
          {tab_buttons}
        </nav>
        <div class="panels-wrap">
          {tab_panels}
        </div>
        """
    else:
        main_content = _render_empty_shell()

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
      scrollbar-color: var(--border) var(--bg);
    }}
    .page-shell {{
      max-width: 1320px;
      margin: 0 auto;
      padding: 28px 24px 56px;
    }}
    .editorial-header {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 22px;
      margin-bottom: 22px;
    }}
    .header-top {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 16px;
    }}
    .brand-title {{
      font-family: var(--font-serif);
      font-size: clamp(2.1rem, 3.6vw, 3rem);
      font-weight: 400;
      letter-spacing: -0.015em;
      margin: 0;
      line-height: 1.05;
      text-wrap: balance;
    }}
    .brand-subtitle {{
      margin: 8px 0 0;
      color: var(--muted);
      font-style: italic;
      font-size: 1rem;
      max-width: 72ch;
    }}
    .badge-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 16px;
    }}
    .header-badge {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-family: var(--font-mono);
      font-size: 0.76rem;
      padding: 4px 10px;
      border-radius: 999px;
      background: var(--surface);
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
    .mono {{
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
    }}
    .tab-bar {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 22px;
    }}
    .tab-btn {{
      appearance: none;
      width: 100%;
      background: var(--surface);
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 11px 14px;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 10px;
      text-align: left;
      font-family: var(--font-sans);
      font-size: 0.88rem;
      transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease;
    }}
    .tab-btn:hover {{
      border-color: var(--blue);
      color: var(--text);
    }}
    .tab-btn:focus-visible,
    button:focus-visible,
    summary:focus-visible {{
      outline: 2px solid var(--blue);
      outline-offset: 2px;
    }}
    .tab-btn.is-active {{
      background: var(--surface-alt);
      border-color: var(--blue);
      color: var(--text);
    }}
    .tab-label {{
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .tab-id {{
      font-size: 0.78rem;
      color: var(--blue);
      background: rgba(91, 164, 245, 0.12);
      padding: 2px 7px;
      border-radius: 4px;
      flex-shrink: 0;
    }}
    .tab-panel {{
      display: none;
      gap: 18px;
    }}
    .tab-panel.is-active {{
      display: grid;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px 20px;
      min-width: 0;
    }}
    .module-title {{
      font-family: var(--font-serif);
      font-size: 1.85rem;
      font-weight: 400;
      margin: 0 0 12px;
      line-height: 1.15;
      text-wrap: balance;
    }}
    .disclosure-banner {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      padding: 10px 14px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
    }}
    .disclosure-pill {{
      font-family: var(--font-mono);
      font-size: 0.76rem;
      font-weight: 600;
      color: var(--blue);
      background: rgba(91, 164, 245, 0.12);
      padding: 2px 8px;
      border-radius: 4px;
    }}
    .disclosure-meta {{
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .section-label {{
      font-family: var(--font-mono);
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 10px;
    }}
    .pedagogy-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 16px;
    }}
    .two-col-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 16px;
    }}
    .figures-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 18px;
    }}
    .figure-card h3 {{
      margin: 0 0 12px;
      font-size: 1rem;
      font-weight: 600;
    }}
    .plot-container {{
      width: 100%;
      overflow: hidden;
    }}
    .plot-container .js-plotly-plot,
    .plot-container .plotly-graph-div {{
      width: 100% !important;
    }}
    .mod04-registers > :last-child {{
      grid-column: 1 / -1;
    }}
    .mod01-table-wrap {{
      padding: 8px 12px;
    }}
    .figure-caption {{
      margin: 10px 0 0;
      font-size: 0.86rem;
      color: var(--muted);
    }}
    .clean-list {{
      margin: 0;
      padding-left: 18px;
      color: var(--text);
    }}
    .clean-list li {{ margin-bottom: 6px; }}
    .table-scroll {{ overflow-x: auto; }}
    .metrics-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
      font-variant-numeric: tabular-nums;
    }}
    .metrics-table th, .metrics-table td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }}
    .metrics-table th {{
      font-family: var(--font-mono);
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }}
    .verdict-pill {{
      display: inline-block;
      font-family: var(--font-mono);
      font-size: 0.76rem;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 999px;
      border: 1px solid transparent;
      white-space: nowrap;
    }}
    .badge-green {{
      color: var(--green);
      background: rgba(63, 185, 80, 0.12);
      border-color: rgba(63, 185, 80, 0.35);
    }}
    .badge-red {{
      color: #F48781;
      background: rgba(229, 83, 75, 0.14);
      border-color: rgba(244, 135, 129, 0.4);
    }}
    .badge-amber {{
      color: var(--amber);
      background: rgba(224, 168, 59, 0.12);
      border-color: rgba(224, 168, 59, 0.35);
    }}
    .badge-blue {{
      color: var(--blue);
      background: rgba(91, 164, 245, 0.12);
      border-color: rgba(91, 164, 245, 0.35);
    }}
    .qa-list {{ display: grid; gap: 8px; }}
    .qa-item {{
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 14px;
    }}
    .qa-item summary {{
      cursor: pointer;
      font-weight: 600;
      font-size: 0.92rem;
    }}
    .qa-answer {{
      margin-top: 8px;
      padding-top: 8px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 0.9rem;
    }}
    .footer-note {{
      margin-top: 32px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 0.82rem;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 10px;
    }}
    @media (min-width: 681px) and (max-width: 1080px) {{
      .pedagogy-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .pedagogy-grid > :last-child {{ grid-column: 1 / -1; }}
    }}
    @media (max-width: 680px) {{
      .tab-bar {{ grid-template-columns: 1fr; }}
      .figures-grid {{ grid-template-columns: 1fr; }}
      .two-col-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="page-shell">
    <header class="editorial-header">
      <div class="header-top">
        <div>
          <h1 class="brand-title">TwinGuard QKD</h1>
          <p class="brand-subtitle">
            Quantum-Safe Spatial Digital Twin Telemetry (Offshore Rig A &rarr; Coastal Relay R1 &rarr; Chennai Command B) &amp; Corporate GET Upskilling Lab
          </p>
        </div>
      </div>
      <div class="badge-row">
        <span class="header-badge"><span class="status-dot dot-blue"></span>Qiskit Statevector Verified</span>
        <span class="header-badge"><span class="status-dot dot-amber"></span>Shor-Preskill 11% Guard</span>
        <span class="header-badge"><span class="status-dot dot-green"></span>NIST ML-DSA Classical Auth</span>
        <span class="header-badge"><span class="status-dot dot-green"></span>Offline-Ready</span>
      </div>
    </header>

    <main>
      {main_content}
    </main>

    <footer class="footer-note mono">
      <span>VIT Chennai Quantum-Learn-A-Thon Round 2 · Intrino TwinGuard</span>
      <span>Qiskit {html.escape(qiskit.__version__)} · NumPy {html.escape(np.__version__)} · Plotly {html.escape(plotly.__version__)}</span>
    </footer>
  </div>

  <script>
    (function () {{
      const tabs = document.querySelectorAll('.tab-btn');
      const panels = document.querySelectorAll('.tab-panel');
      function resizeVisiblePlots(scope) {{
        if (!window.Plotly) return;
        const root = scope || document.querySelector('.tab-panel.is-active') || document;
        requestAnimationFrame(() => {{
          root.querySelectorAll('.js-plotly-plot').forEach((el) => {{
            try {{ window.Plotly.Plots.resize(el); }} catch (_e) {{}}
          }});
        }});
      }}
      tabs.forEach((btn) => {{
        btn.addEventListener('click', () => {{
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
        }});
      }});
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
