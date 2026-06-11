"""Differential analysis computations over a :class:`RunGroup`.

All functions return polars DataFrames and contain no plotting or I/O beyond
the cached extractors in :mod:`cube_factor_analysis.extract`. The unit of
comparison across configurations is the per-thread mean (a total divided by the
run's thread count), which is comparable even when the rank/thread split differs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from cube_factor_analysis import extract

if TYPE_CHECKING:
    from pathlib import Path

    from cube_factor_analysis.runs import Run, RunGroup

#: Region classes reported in the time breakdown, in stacking order.
BREAKDOWN_ORDER: tuple[str, ...] = ("COMP", "MPI", "OMP_SYNC", "INIT")


def wallclock_table(
    group: RunGroup, which: str = "scout", cache: Path | None = None
) -> pl.DataFrame:
    """Return wallclock time per run, ordered by the group's primary factor.

    Columns: ``run, ranks, threads, x, wallclock``.
    """
    rows = [
        {
            "run": run.name,
            "ranks": run.ranks,
            "threads": run.threads,
            "x": group.x_factor.value(run),
            "wallclock": extract.wallclock(run, which),
        }
        for run in group.runs
    ]
    return pl.DataFrame(rows).sort("x")


def metric_matrix(
    group: RunGroup,
    metrics: tuple[str, ...] = extract.DEFAULT_METRICS,
    which: str = "scout",
    cache: Path | None = None,
) -> pl.DataFrame:
    """Return a wide metric × run matrix of per-thread-mean values.

    The first column is ``metric``; one further column per run (named by the
    run directory), ordered by the group's primary factor.
    """
    frames = [extract.program_totals(run, metrics, which, cache) for run in group.runs]
    long = pl.concat(frames)
    run_order = [run.name for run in group.runs]
    wide = (
        long.select("metric", "run", "per_thread_mean")
        .pivot(on="run", index="metric", values="per_thread_mean")
        .select("metric", *run_order)
    )
    # Preserve the metric ordering of ``metrics``.
    order = pl.DataFrame({"metric": list(metrics), "_o": range(len(metrics))})
    return wide.join(order, on="metric", how="left").sort("_o").drop("_o")


def baseline_deltas(group: RunGroup, matrix: pl.DataFrame) -> pl.DataFrame:
    """Return absolute and relative change of each metric versus the baseline.

    For every run column in ``matrix`` (other than the baseline) two columns are
    produced: ``<run>_abs`` (run − baseline) and ``<run>_pct`` (percent change).
    """
    base = group.baseline.name
    base_col = pl.col(base)
    exprs: list[pl.Expr] = [pl.col("metric"), base_col.alias(f"{base}_baseline")]
    for run in group.runs:
        if run.name == base:
            continue
        col = pl.col(run.name)
        exprs.append((col - base_col).alias(f"{run.name}_abs"))
        exprs.append(
            pl.when(base_col != 0)
            .then((col - base_col) / base_col * 100)
            .otherwise(None)
            .alias(f"{run.name}_pct"),
        )
    return matrix.select(exprs)


def scaling(group: RunGroup, which: str = "scout", cache: Path | None = None) -> pl.DataFrame:
    """Return configuration speedup and efficiency relative to the baseline.

    Cores are held constant across this sweep, so this is *configuration*
    speedup (baseline wallclock / run wallclock), not classic strong scaling.
    ``efficiency`` normalises speedup to the best run (best == 1.0).

    Columns: ``run, ranks, threads, x, wallclock, speedup, efficiency``.
    """
    wall = wallclock_table(group, which, cache)
    base_wall = wall.filter(pl.col("run") == group.baseline.name)["wallclock"].item()
    best_wall = wall["wallclock"].min()
    return wall.with_columns(
        (base_wall / pl.col("wallclock")).alias("speedup"),
        (best_wall / pl.col("wallclock")).alias("efficiency"),
    )


def time_breakdown(
    group: RunGroup, which: str = "scout", cache: Path | None = None
) -> pl.DataFrame:
    """Return the per-thread-mean time per region class for each run.

    Columns: ``run, ranks, threads, x`` followed by one column per region class
    in :data:`BREAKDOWN_ORDER` (seconds, per-thread mean).
    """
    rows: list[dict[str, object]] = []
    for run in group.runs:
        tree = extract.calltree_time(run, which, cache)
        per_class = tree.group_by("region_class").agg(
            (pl.col("time").sum() / run.threads_total).alias("seconds")
        )
        seconds = dict(zip(per_class["region_class"], per_class["seconds"], strict=True))
        rows.append(
            {
                "run": run.name,
                "ranks": run.ranks,
                "threads": run.threads,
                "x": group.x_factor.value(run),
                **{cls: float(seconds.get(cls, 0.0)) for cls in BREAKDOWN_ORDER},
            }
        )
    return pl.DataFrame(rows).sort("x")


def imbalance_distribution(
    group: RunGroup,
    metric: str = "time",
    which: str = "scout",
    cache: Path | None = None,
) -> pl.DataFrame:
    """Return per-thread ``metric`` totals for every run (one row per location).

    Columns: ``run, x, node, process, thread, value``.
    """
    x = {run.name: group.x_factor.value(run) for run in group.runs}
    frames = [extract.location_values(run, metric, which, cache) for run in group.runs]
    return (
        pl.concat(frames)
        .with_columns(pl.col("run").replace_strict(x, return_dtype=pl.Int64).alias("x"))
        .sort("x")
    )


def imbalance_summary(
    group: RunGroup,
    metric: str = "time",
    which: str = "scout",
    cache: Path | None = None,
) -> pl.DataFrame:
    """Summarise the across-thread distribution of ``metric`` per run.

    The ``imbalance_factor`` (maximum / mean) is the classic load-imbalance
    measure: 1.0 is perfectly balanced, higher means some threads do more work.

    Columns: ``run, x, mean, minimum, maximum, std, imbalance_factor``.
    """
    dist = imbalance_distribution(group, metric, which, cache)
    return (
        dist.group_by("run", "x")
        .agg(
            pl.col("value").mean().alias("mean"),
            pl.col("value").min().alias("minimum"),
            pl.col("value").max().alias("maximum"),
            pl.col("value").std().alias("std"),
            (pl.col("value").max() / pl.col("value").mean()).alias("imbalance_factor"),
        )
        .sort("x")
    )


def routine_diff(
    run_a: Run,
    run_b: Run,
    which: str = "scout",
    cache: Path | None = None,
    top_n: int = 15,
) -> pl.DataFrame:
    """Return the routines whose per-thread-mean exclusive time changed most.

    Exclusive ``time`` is aggregated by region name in each run, joined, and
    ranked by the absolute per-thread-mean difference ``run_b - run_a``.

    Columns: ``region_name, region_class, <a>, <b>, delta, pct``.
    """

    def by_region(run: Run) -> pl.DataFrame:
        tree = extract.calltree_time(run, which, cache)
        return tree.group_by("region_name", "region_class").agg(
            (pl.col("time").sum() / run.threads_total).alias(run.name)
        )

    a = by_region(run_a)
    b = by_region(run_b)
    joined = a.join(b, on=["region_name", "region_class"], how="full", coalesce=True).fill_null(0.0)
    delta = pl.col(run_b.name) - pl.col(run_a.name)
    return (
        joined.with_columns(
            delta.alias("delta"),
            pl.when(pl.col(run_a.name) != 0)
            .then(delta / pl.col(run_a.name) * 100)
            .otherwise(None)
            .alias("pct"),
        )
        .sort(pl.col("delta").abs(), descending=True)
        .head(top_n)
        .select("region_name", "region_class", run_a.name, run_b.name, "delta", "pct")
    )


def fastest_run(group: RunGroup, which: str = "scout", cache: Path | None = None) -> Run:
    """Return the run with the lowest wallclock time in the group."""
    wall = wallclock_table(group, which, cache)
    name = wall.sort("wallclock").head(1)["run"].item()
    return group.run_by_name(name)
