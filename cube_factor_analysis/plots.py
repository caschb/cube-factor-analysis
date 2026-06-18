"""Matplotlib figure builders for differential factor analysis.

Each function takes already-computed DataFrames (from
:mod:`cube_factor_analysis.diff_engine`) plus the :class:`RunGroup`, writes a PNG
to ``out``, and returns its path. The non-interactive ``Agg`` backend is used so
figures render without a display.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib as mpl
import polars as pl

mpl.use("Agg")
import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from pathlib import Path

    from cube_factor_analysis.runs import RunGroup

#: Stable colours per region class for the breakdown chart.
CLASS_COLOURS: dict[str, str] = {
    "COMP": "#4c78a8",
    "MPI": "#e45756",
    "OMP_SYNC": "#f58518",
    "INIT": "#9d9d9d",
}

_FIGSIZE = (8.0, 4.8)
_DPI = 120


def _run_labels(group: RunGroup) -> list[str]:
    """Return ``ranksxthreads`` axis labels in group order."""
    return [f"{r.ranks}x{r.threads}" for r in group.runs]


def _finish(fig: plt.Figure, out: Path) -> Path:
    """Tighten layout, save, and close ``fig``; return ``out``."""
    fig.tight_layout()
    fig.savefig(out, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def wallclock_and_scaling(scaling: pl.DataFrame, group: RunGroup, out: Path) -> Path:
    """Bar chart of wallclock with an overlaid speedup line."""
    labels = _run_labels(group)
    x = range(len(labels))
    wall = scaling["wallclock"].to_list()
    speedup = scaling["speedup"].to_list()

    fig, ax = plt.subplots(figsize=_FIGSIZE)
    base_idx = [r.name for r in group.runs].index(group.baseline.name)
    colours = ["#54a24b" if i == base_idx else "#4c78a8" for i in x]
    ax.bar(x, wall, color=colours)
    ax.set_ylabel("Wallclock (s)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel(
        f"{group.x_factor.name} x {group.complement_factor.name}"
        if group.complement_factor
        else group.x_factor.name
    )
    for i, v in zip(x, wall, strict=True):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)

    ax2 = ax.twinx()
    ax2.plot(x, speedup, color="#e45756", marker="o", label="speedup vs baseline")
    ax2.axhline(1.0, color="#e45756", ls=":", lw=0.8)
    ax2.set_ylabel("Speedup (baseline / run)")
    ax2.legend(loc="upper right", fontsize=8)
    ax.set_title(f"Wallclock and configuration speedup (baseline {group.baseline.name})")
    return _finish(fig, out)


def time_breakdown_stacked(breakdown: pl.DataFrame, group: RunGroup, out: Path) -> Path:
    """Stacked bars of per-thread-mean time by region class."""
    labels = _run_labels(group)
    x = range(len(labels))
    classes = [c for c in CLASS_COLOURS if c in breakdown.columns]

    fig, ax = plt.subplots(figsize=_FIGSIZE)
    bottom = [0.0] * len(labels)
    for cls in classes:
        vals = breakdown[cls].to_list()
        ax.bar(x, vals, bottom=bottom, label=cls, color=CLASS_COLOURS[cls])
        bottom = [b + v for b, v in zip(bottom, vals, strict=True)]
    ax.set_ylabel("Per-thread mean time (s)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel("ranks x threads")
    ax.set_title("Time breakdown by region class")
    ax.legend(fontsize=8)
    return _finish(fig, out)


def metric_vs_factor(
    matrix: pl.DataFrame,
    group: RunGroup,
    metrics: list[str],
    out: Path,
) -> Path:
    """Line plot of selected metrics (per-thread mean) versus the primary factor."""
    run_names = [r.name for r in group.runs]
    xvals = [group.x_factor.value(r) for r in group.runs]

    fig, ax = plt.subplots(figsize=_FIGSIZE)
    for metric in metrics:
        row = matrix.filter(matrix["metric"] == metric)
        if row.is_empty():
            continue
        yvals = [row[name].item() for name in run_names]
        ax.plot(xvals, yvals, marker="o", label=metric)
    if group.x_factor.log2:
        ax.set_xscale("log", base=2)
        ax.set_xticks(xvals)
        ax.set_xticklabels([str(v) for v in xvals])
    ax.set_xlabel(group.x_factor.name)
    ax.set_ylabel("Per-thread mean (s)")
    ax.set_title("Metric trends across the factor sweep")
    ax.legend(fontsize=8)
    ax.grid(visible=True, ls=":", lw=0.5)
    return _finish(fig, out)


def waitstate_heatmap(matrix: pl.DataFrame, group: RunGroup, out: Path) -> Path:
    """Row-normalised heatmap of metrics (rows) across runs (columns)."""
    run_names = [r.name for r in group.runs]
    labels = _run_labels(group)
    metrics = matrix["metric"].to_list()
    data = matrix.select(run_names).to_numpy()
    # Normalise each row to its own maximum so every metric is comparable.
    row_max = data.max(axis=1, keepdims=True)
    norm = data / row_max.clip(min=1e-12)

    fig, ax = plt.subplots(figsize=(max(6.0, len(labels) * 0.9), max(4.0, len(metrics) * 0.32)))
    im = ax.imshow(norm, aspect="auto", cmap="magma")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels(metrics, fontsize=7)
    ax.set_title("Metrics across runs (row-normalised to max)")
    fig.colorbar(im, ax=ax, label="fraction of row max")
    return _finish(fig, out)


def imbalance_box(distribution: pl.DataFrame, group: RunGroup, out: Path) -> Path:
    """Box plot of the per-thread time distribution with the imbalance factor."""
    labels = _run_labels(group)
    positions = range(1, len(labels) + 1)
    data = [distribution.filter(pl.col("run") == run.name)["value"].to_list() for run in group.runs]
    factor = [max(vals) / (sum(vals) / len(vals)) if vals else 1.0 for vals in data]

    fig, ax = plt.subplots(figsize=_FIGSIZE)
    ax.boxplot(data, positions=list(positions), showmeans=True, widths=0.6)
    ax.set_ylabel("Per-thread time (s)")
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_xlabel("ranks x threads")

    ax2 = ax.twinx()
    ax2.plot(
        list(positions),
        factor,
        color="#e45756",
        marker="s",
        label="imbalance factor (max/mean)",
    )
    ax2.axhline(1.0, color="#e45756", ls=":", lw=0.8)
    ax2.set_ylabel("Load imbalance factor")
    ax.set_title("Across-thread load imbalance (distribution over all threads)")
    ax2.legend(loc="upper right", fontsize=8)
    return _finish(fig, out)


def routine_diff_bars(diff: pl.DataFrame, run_a: str, run_b: str, out: Path) -> Path:
    """Horizontal bars of the largest per-routine changes between two runs."""
    names = diff["region_name"].to_list()
    deltas = diff["delta"].to_list()
    classes = diff["region_class"].to_list()
    # Plot largest movers at the top.
    order = list(range(len(names)))[::-1]
    y = range(len(names))
    colours = [CLASS_COLOURS.get(classes[i], "#666666") for i in order]

    fig, ax = plt.subplots(figsize=(8.0, max(3.5, len(names) * 0.4)))
    ax.barh(list(y), [deltas[i] for i in order], color=colours)
    ax.set_yticks(list(y))
    ax.set_yticklabels([_short(names[i]) for i in order], fontsize=7)
    ax.axvline(0.0, color="black", lw=0.6)
    ax.set_xlabel(f"Δ per-thread mean time (s):  {run_b} − {run_a}")
    ax.set_title(f"Top routine changes: {run_a} → {run_b}")
    return _finish(fig, out)


def _short(name: str, width: int = 42) -> str:
    """Truncate a long region name for axis labels."""
    return name if len(name) <= width else name[: width - 1] + "…"
