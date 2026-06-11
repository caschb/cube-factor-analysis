"""Assemble figures and tables into a self-contained HTML / Markdown report."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from jinja2 import Template

from cube_factor_analysis import diff_engine as de
from cube_factor_analysis import extract, plots

if TYPE_CHECKING:
    from pathlib import Path

    from cube_factor_analysis.runs import RunGroup

#: Metrics highlighted in the trend line plot (clearest differential signal).
TREND_METRICS: tuple[str, ...] = (
    "omp_ibarrier_wait",
    "mpi_wait_nxn",
    "critical_imbalance_impact",
    "delay_ompidle",
)

_HTML = Template(
    """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Factor analysis — {{ group }}</title>
<style>
 body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 2rem auto;
        max-width: 980px; color: #222; line-height: 1.5; }
 h1 { border-bottom: 2px solid #4c78a8; padding-bottom: .3rem; }
 h2 { margin-top: 2.2rem; color: #2a4d69; }
 img { max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 4px; }
 table { border-collapse: collapse; font-size: .85rem; margin: .6rem 0; }
 th, td { border: 1px solid #ccc; padding: 3px 8px; text-align: right; }
 th:first-child, td:first-child { text-align: left; }
 thead th { background: #f0f4f8; }
 .meta { color: #666; font-size: .9rem; }
 .takeaway { background: #f6f8fa; border-left: 4px solid #54a24b; padding: .6rem 1rem; }
</style></head><body>
<h1>Differential factor analysis: {{ group }}</h1>
<p class="meta">Profile source: <code>{{ which }}.cubex</code> &middot;
   {{ n_runs }} runs &middot; baseline <code>{{ baseline }}</code> &middot;
   primary factor <strong>{{ x_factor }}</strong>{% if complement %} (complement
   <strong>{{ complement }}</strong>){% endif %}.</p>
<div class="takeaway">{{ takeaway }}</div>

<h2>1. Configuration overview</h2>
{{ overview_table }}

<h2>2. Wallclock and scaling</h2>
<img src="figures/wallclock_scaling.png" alt="wallclock and speedup">
{{ scaling_table }}

<h2>3. Time breakdown by region class</h2>
<p>Per-thread mean seconds split into computation (incl. OpenMP worksharing),
   MPI communication, OpenMP synchronisation, and MPI init/finalize.</p>
<img src="figures/time_breakdown.png" alt="time breakdown">
{{ breakdown_table }}

<h2>4. Wait-state diagnosis</h2>
<img src="figures/metric_trends.png" alt="metric trends">
<img src="figures/waitstate_heatmap.png" alt="metric heatmap">

<h2>5. Per-routine differences: {{ diff_a }} &rarr; {{ diff_b }}</h2>
<img src="figures/routine_diff.png" alt="routine diff">
{{ routine_table }}

<h2>Appendix: full metric matrix (per-thread mean, s)</h2>
{{ matrix_table }}
<p class="meta">CSV exports of every table are in <code>tables/</code>.</p>
</body></html>
"""
)


#: Values smaller than this (in magnitude) are shown in scientific notation.
_SMALL_VALUE = 1e-3


def _fmt(value: object) -> str:
    """Format a cell value for display."""
    if isinstance(value, float):
        if value != 0 and abs(value) < _SMALL_VALUE:
            return f"{value:.2e}"
        return f"{value:.3f}"
    return "" if value is None else str(value)


def _to_html(df: pl.DataFrame) -> str:
    """Render a polars DataFrame as a plain HTML table."""
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{_fmt(v)}</td>" for v in row) + "</tr>" for row in df.iter_rows()
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _to_markdown(df: pl.DataFrame) -> str:
    """Render a polars DataFrame as a GitHub-flavoured Markdown table."""
    header = "| " + " | ".join(df.columns) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in df.iter_rows()]
    return "\n".join([header, rule, *rows])


def _takeaway(scaling: pl.DataFrame) -> str:
    """Compose a one-line headline summarising the sweep."""
    best = scaling.sort("wallclock").head(1)
    worst = scaling.sort("wallclock", descending=True).head(1)
    return (
        f"Best configuration is <strong>{best['run'].item()}</strong> at "
        f"{best['wallclock'].item():.1f}s; the slowest "
        f"({worst['run'].item()}) is {worst['wallclock'].item() / best['wallclock'].item():.2f}× "
        f"slower. Moving work from OpenMP threads to MPI ranks trades shrinking "
        f"OpenMP barrier waits against rising MPI communication and init costs."
    )


def build_report(
    group: RunGroup,
    out_dir: Path,
    which: str = "scout",
    cache: Path | None = None,
) -> Path:
    """Compute all analyses, render figures and tables, and write the report.

    Returns
    -------
    Path
        Path to the generated ``report.html``.

    """
    figures = out_dir / "figures"
    tables = out_dir / "tables"

    # --- computations ---
    scaling = de.scaling(group, which, cache)
    breakdown = de.time_breakdown(group, which, cache)
    matrix = de.metric_matrix(group, extract.DEFAULT_METRICS, which, cache)
    deltas = de.baseline_deltas(group, matrix)
    imbalance_dist = de.imbalance_distribution(group, "time", which, cache)
    imbalance = de.imbalance_summary(group, "time", which, cache)
    run_a, run_b = group.runs[0], group.runs[-1]
    rdiff = de.routine_diff(run_a, run_b, which, cache)

    overview = pl.DataFrame(
        {
            "run": [r.name for r in group.runs],
            "ranks": [r.ranks for r in group.runs],
            "threads": [r.threads for r in group.runs],
            "nodes": [r.nodes for r in group.runs],
            "threads_total": [r.threads_total for r in group.runs],
        }
    )

    # --- figures ---
    plots.wallclock_and_scaling(scaling, group, figures / "wallclock_scaling.png")
    plots.time_breakdown_stacked(breakdown, group, figures / "time_breakdown.png")
    plots.metric_vs_factor(matrix, group, list(TREND_METRICS), figures / "metric_trends.png")
    plots.waitstate_heatmap(matrix, group, figures / "waitstate_heatmap.png")
    plots.imbalance_box(imbalance_dist, group, figures / "imbalance.png")
    plots.routine_diff_bars(rdiff, run_a.name, run_b.name, figures / "routine_diff.png")

    # --- table CSV exports ---
    for name, df in {
        "overview": overview,
        "scaling": scaling,
        "time_breakdown": breakdown,
        "metric_matrix": matrix,
        "baseline_deltas": deltas,
        "imbalance": imbalance,
        "routine_diff": rdiff,
    }.items():
        df.write_csv(tables / f"{name}.csv")

    # --- render ---
    html = _HTML.render(
        group=group.name,
        which=which,
        n_runs=len(group.runs),
        baseline=group.baseline.name,
        x_factor=group.x_factor.name,
        complement=group.complement_factor.name if group.complement_factor else None,
        takeaway=_takeaway(scaling),
        overview_table=_to_html(overview),
        scaling_table=_to_html(scaling),
        breakdown_table=_to_html(breakdown),
        matrix_table=_to_html(matrix),
        routine_table=_to_html(rdiff),
        diff_a=run_a.name,
        diff_b=run_b.name,
    )
    report_path = out_dir / "report.html"
    report_path.write_text(html, encoding="utf-8")

    md = _markdown_report(group, which, scaling, breakdown, rdiff, run_a.name, run_b.name)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    return report_path


def _markdown_report(
    group: RunGroup,
    which: str,
    scaling: pl.DataFrame,
    breakdown: pl.DataFrame,
    rdiff: pl.DataFrame,
    diff_a: str,
    diff_b: str,
) -> str:
    """Build a Markdown sibling of the HTML report."""
    return "\n\n".join(
        [
            f"# Differential factor analysis: {group.name}",
            f"_Source `{which}.cubex` · baseline `{group.baseline.name}` · "
            f"primary factor **{group.x_factor.name}**._",
            _takeaway(scaling).replace("<strong>", "**").replace("</strong>", "**"),
            "## Wallclock and scaling",
            _to_markdown(scaling),
            "## Time breakdown by region class (per-thread mean s)",
            _to_markdown(breakdown),
            f"## Per-routine differences: {diff_a} → {diff_b}",
            _to_markdown(rdiff),
            "_Figures and CSV tables are in `figures/` and `tables/`._",
        ]
    )
