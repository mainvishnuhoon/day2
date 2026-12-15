"""Swiss Precision dark editorial theme and offline preview utilities."""

from __future__ import annotations

import html
import sys
import tempfile
from pathlib import Path
from typing import Any

from plotly.offline.offline import get_plotlyjs

from src.module_contract import validate_module_dict

PALETTE: dict[str, str] = {
    "bg": "#0E1013",
    "surface": "#15191F",
    "surface_alt": "#1B2028",
    "border": "#262C36",
    "grid": "#222831",
    "text": "#ECEFF4",
    "muted": "#9AA4B2",
    "blue": "#5BA4F5",
    "red": "#E5534B",
    "green": "#3FB950",
    "amber": "#E0A83B",
}

FONTS: dict[str, str] = {
    "serif": "'Instrument Serif', Georgia, 'Times New Roman', serif",
    "sans": "'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
    "mono": "'IBM Plex Mono', 'Cascadia Mono', 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace",
}


def apply_swiss_layout(fig: Any, title: str = "", height: int = 400) -> Any:
    """Apply the Swiss Precision dark editorial layout to a Plotly figure."""
    fig.update_layout(
        title={
            "text": title,
            "font": {
                "family": FONTS["sans"],
                "size": 15,
                "color": PALETTE["text"],
            },
            "x": 0.02,
            "xanchor": "left",
        }
        if title
        else None,
        height=height,
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["bg"],
        font={
            "family": FONTS["sans"],
            "size": 12,
            "color": PALETTE["text"],
        },
        margin={"l": 54, "r": 24, "t": 52 if title else 28, "b": 48},
        xaxis={
            "gridcolor": PALETTE["grid"],
            "linecolor": PALETTE["border"],
            "zerolinecolor": PALETTE["border"],
            "tickfont": {"family": FONTS["mono"], "size": 11, "color": PALETTE["muted"]},
            "title_font": {"family": FONTS["sans"], "size": 12, "color": PALETTE["muted"]},
        },
        yaxis={
            "gridcolor": PALETTE["grid"],
            "linecolor": PALETTE["border"],
            "zerolinecolor": PALETTE["border"],
            "tickfont": {"family": FONTS["mono"], "size": 11, "color": PALETTE["muted"]},
            "title_font": {"family": FONTS["sans"], "size": 12, "color": PALETTE["muted"]},
        },
        legend={
            "bgcolor": "rgba(21, 25, 31, 0.85)",
            "bordercolor": PALETTE["border"],
            "borderwidth": 1,
            "font": {"family": FONTS["sans"], "size": 11, "color": PALETTE["text"]},
        },
        hoverlabel={
            "bgcolor": PALETTE["surface_alt"],
            "bordercolor": PALETTE["border"],
            "font": {"family": FONTS["mono"], "size": 12, "color": PALETTE["text"]},
        },
    )
    return fig


def render_plotly(fig: Any, div_id: str | None = None) -> str:
    """Render a Plotly figure as an HTML fragment without duplicating plotly.js."""
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id=div_id,
        config={"responsive": True, "displaylogo": False},
    )


def _preview_dir() -> Path:
    if sys.platform.startswith("win"):
        return Path(tempfile.gettempdir())
    return Path("/tmp")


def write_self_preview(mod_data: dict, filename: str) -> Path:
    """Write a standalone offline preview HTML with inline plotly.js for one module."""
    validated = validate_module_dict(mod_data)
    out_path = _preview_dir() / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)

    disc = validated["simulator_disclosure"]
    prereq_items = "".join(f"<li>{html.escape(item)}</li>" for item in validated["prerequisites"])
    assumption_items = "".join(f"<li>{html.escape(item)}</li>" for item in validated["assumptions"])
    limitation_items = "".join(f"<li>{html.escape(item)}</li>" for item in validated["limitations"])

    figures_blocks = "".join(
        f"""
        <section class="card">
          <h3>{html.escape(fig_item["title"])}</h3>
          <div class="plot-wrap">{fig_item["html"]}</div>
          <p class="caption">{html.escape(fig_item["caption"])}</p>
        </section>
        """
        for fig_item in validated["figures_html"]
    )

    metrics_rows = "".join(
        f"""
        <tr>
          <td>{html.escape(row["metric"])}</td>
          <td class="mono">{html.escape(row["baseline"])}</td>
          <td class="mono">{html.escape(row["observed"])}</td>
          <td class="mono">{html.escape(row["threshold_or_target"])}</td>
          <td class="mono">{html.escape(row["verdict"])}</td>
        </tr>
        """
        for row in validated["metrics_table"]
    )

    qa_blocks = "".join(
        f"""
        <details class="qa-item">
          <summary>{html.escape(item["q"])}</summary>
          <p>{html.escape(item["a"])}</p>
        </details>
        """
        for item in validated["observation_questions"]
    )

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Preview {html.escape(validated["id"])} — {html.escape(validated["title"])}</title>
  <script>{get_plotlyjs()}</script>
  <style>
    :root {{
      --bg: {PALETTE["bg"]};
      --surface: {PALETTE["surface"]};
      --surface-alt: {PALETTE["surface_alt"]};
      --border: {PALETTE["border"]};
      --text: {PALETTE["text"]};
      --muted: {PALETTE["muted"]};
      --blue: {PALETTE["blue"]};
      --green: {PALETTE["green"]};
      --amber: {PALETTE["amber"]};
      --red: {PALETTE["red"]};
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 28px; background: var(--bg); color: var(--text);
      font-family: {FONTS["sans"]}; line-height: 1.55;
    }}
    .wrap {{ max-width: 1180px; margin: 0 auto; display: grid; gap: 18px; }}
    .card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 10px; padding: 18px 20px;
    }}
    h1 {{ font-family: {FONTS["serif"]}; font-size: 2rem; margin: 0 0 6px; font-weight: 400; }}
    h2, h3 {{ margin: 0 0 10px; font-size: 1rem; letter-spacing: 0.02em; }}
    .banner {{
      background: var(--surface-alt); border-left: 3px solid var(--blue);
      padding: 12px 16px; border-radius: 6px; font-family: {FONTS["mono"]}; font-size: 0.85rem;
    }}
    .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }}
    .mono {{ font-family: {FONTS["mono"]}; font-size: 0.88rem; }}
    .caption {{ color: var(--muted); font-size: 0.88rem; margin: 10px 0 0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; }}
    details.qa-item {{
      border: 1px solid var(--border); border-radius: 6px; padding: 10px 14px;
      background: var(--surface-alt); margin-top: 8px;
    }}
    details.qa-item summary {{ cursor: pointer; font-weight: 600; }}
    ul {{ margin: 8px 0 0; padding-left: 20px; color: var(--muted); }}
  </style>
</head>
<body>
  <main class="wrap">
    <section class="card">
      <h1>[{html.escape(validated["id"])}] {html.escape(validated["title"])}</h1>
      <div class="banner">
        {html.escape(disc["mode_label"])} · {html.escape(disc["simulator"])} · Qiskit {html.escape(disc["qiskit_version"])} · NumPy {html.escape(disc["numpy_version"])}
      </div>
    </section>
    <section class="grid-3">
      <div class="card"><h3>Objective</h3><p>{html.escape(validated["objective"])}</p></div>
      <div class="card"><h3>Prerequisites</h3><ul>{prereq_items}</ul></div>
      <div class="card"><h3>Expected Learning Outcome</h3><p>{html.escape(validated["learning_outcome"])}</p></div>
    </section>
    <section class="card">
      <h3>Interactive Lab Bench</h3>
      {validated["interactive_html"]}
    </section>
    {figures_blocks}
    <section class="card">
      <h3>Quantitative Verification &amp; Metrics</h3>
      <table>
        <thead><tr><th>Metric</th><th>Baseline</th><th>Observed</th><th>Threshold / Target</th><th>Verdict</th></tr></thead>
        <tbody>{metrics_rows}</tbody>
      </table>
    </section>
    <section class="card">
      <h3>Interpretation Guide</h3>
      <p>{html.escape(validated["interpretation_guide"])}</p>
      <h3 style="margin-top:16px;">Observation Questions (GET Trainees)</h3>
      {qa_blocks}
    </section>
    <section class="grid-3">
      <div class="card"><h3>Assumptions</h3><ul>{assumption_items}</ul></div>
      <div class="card"><h3>Limitations</h3><ul>{limitation_items}</ul></div>
      <div class="card"><h3>Conclusion</h3><p>{html.escape(validated["conclusion"])}</p></div>
    </section>
  </main>
</body>
</html>
"""
    out_path.write_text(document, encoding="utf-8")
    return out_path
