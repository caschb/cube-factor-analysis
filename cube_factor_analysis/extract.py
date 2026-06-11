"""Extract tidy polars frames from CUBE profiles, with parquet caching.

Reading ``.cubex`` files (especially through the CubeLib subprocess tools) is
the slow part of any analysis, so every extractor caches its result to parquet
keyed by the run, the kind of extraction, and the profile's modification time.
A second run of the report regenerates instantly from cache.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

import polars as pl
from pycubetools import CubeExperiment

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from cube_factor_analysis.runs import Run

RegionClass = Literal["COMP", "MPI", "OMP_SYNC", "INIT"]

#: Curated grouping of SCOUT metrics into families for the heatmap / totals.
METRIC_FAMILIES: dict[str, tuple[str, ...]] = {
    "Time": ("time",),
    "MPI point-to-point waits": (
        "mpi_latesender",
        "mpi_latesender_wo",
        "mpi_latereceiver",
    ),
    "MPI collective waits": (
        "mpi_barrier_wait",
        "mpi_wait_nxn",
        "mpi_nxn_completion",
        "mpi_earlyreduce",
        "mpi_latebroadcast",
    ),
    "OMP synchronisation": (
        "omp_ibarrier_wait",
        "omp_ebarrier_wait",
        "omp_lock_contention_critical",
    ),
    "OMP management": ("omp_management", "omp_fork"),
    "Critical path": (
        "critical_path",
        "critical_imbalance_impact",
        "inter_partition_imbalance",
    ),
    "Delay costs": (
        "delay_latesender",
        "delay_latereceiver",
        "delay_barrier",
        "delay_ompbarrier",
        "delay_ompidle",
    ),
}

#: Flat, de-duplicated list of metrics totalled for the metric matrix.
DEFAULT_METRICS: tuple[str, ...] = tuple(
    dict.fromkeys(m for metrics in METRIC_FAMILIES.values() for m in metrics)
)

_MPI_INIT_RE = re.compile(r"^MPI_(Init|Finalize)")
#: OpenMP constructs that are pure synchronisation/overhead (not compute).
_OMP_SYNC_RE = re.compile(r"barrier|critical|atomic|ordered|taskwait|flush", re.IGNORECASE)


def classify_region(name: str) -> RegionClass:
    """Classify a call-tree region by its name.

    The SCOUT metric tree has no computation/MPI/OMP category hierarchy, so the
    coarse breakdown is recovered from region names. OpenMP worksharing bodies
    (``!$omp do``/``parallel``/``single``) are the actual computation and count
    as ``COMP``; only barriers and lock constructs count as ``OMP_SYNC``.
    """
    if _MPI_INIT_RE.match(name):
        return "INIT"
    if name.startswith("MPI_"):
        return "MPI"
    if name.startswith("!$omp") and _OMP_SYNC_RE.search(name):
        return "OMP_SYNC"
    return "COMP"


def open_experiment(run: Run, which: str = "scout") -> CubeExperiment:
    """Open the requested profile for ``run`` as a :class:`CubeExperiment`."""
    return CubeExperiment(run.cubex(which))


def _cache_key(run: Run, kind: str, which: str) -> str:
    """Build a parquet filename keyed by run, kind, and profile mtime."""
    mtime = int(run.cubex(which).stat().st_mtime)
    return f"{run.name}__{which}__{kind}__{mtime}.parquet"


def _cached(
    cache: Path | None,
    run: Run,
    kind: str,
    which: str,
    builder: Callable[[], pl.DataFrame],
) -> pl.DataFrame:
    """Return a cached frame for ``kind`` or build, cache, and return it."""
    if cache is None:
        return builder()
    path = cache / _cache_key(run, kind, which)
    if path.exists():
        return pl.read_parquet(path)
    frame = builder()
    frame.write_parquet(path)
    return frame


def wallclock(run: Run, which: str = "scout") -> float:
    """Return the wallclock time (seconds) reported by the profile."""
    return float(open_experiment(run, which).info_basic()["wallclock_time"])


def program_totals(
    run: Run,
    metrics: tuple[str, ...] = DEFAULT_METRICS,
    which: str = "scout",
    cache: Path | None = None,
) -> pl.DataFrame:
    """Return program-wide totals per metric for ``run``.

    The program total is the sum of the exclusive, thread-aggregated values over
    all call-tree nodes (a single multi-metric ``cube_dump``). ``per_thread_mean``
    divides by the total thread count to give a figure comparable across
    configurations.

    Returns
    -------
    pl.DataFrame
        Columns: ``run, ranks, threads, metric, total, per_thread_mean``.

    """

    def build() -> pl.DataFrame:
        exp = open_experiment(run, which)
        dump = exp.dump(metrics=metrics, cnodes="all", threads="aggr")
        totals = (
            dump.filter(pl.col("thread_id") == -1)
            .group_by("metric")
            .agg(pl.col("value").sum().alias("total"))
        )
        return totals.with_columns(
            pl.lit(run.name).alias("run"),
            pl.lit(run.ranks).alias("ranks"),
            pl.lit(run.threads).alias("threads"),
            (pl.col("total") / run.threads_total).alias("per_thread_mean"),
        ).select("run", "ranks", "threads", "metric", "total", "per_thread_mean")

    return _cached(cache, run, "totals", which, build)


def calltree_time(run: Run, which: str = "scout", cache: Path | None = None) -> pl.DataFrame:
    """Return exclusive ``time`` per call-tree node with region classification.

    Returns
    -------
    pl.DataFrame
        Columns: ``run, cnode_id, region_name, region_class, time``.
        ``time`` is the exclusive, thread-aggregated seconds for that node.

    """

    def build() -> pl.DataFrame:
        exp = open_experiment(run, which)
        tree = exp.calltree(metric="time", inclusive=False).select(
            "cnode_id", pl.col("name").alias("region_name"), pl.col("value").alias("time")
        )
        classified = tree.with_columns(
            pl.col("region_name")
            .fill_null("")
            .map_elements(classify_region, return_dtype=pl.String)
            .alias("region_class"),
            pl.lit(run.name).alias("run"),
        )
        return classified.select("run", "cnode_id", "region_name", "region_class", "time")

    return _cached(cache, run, "calltree_time", which, build)


def location_values(
    run: Run,
    metric: str = "time",
    which: str = "scout",
    cache: Path | None = None,
) -> pl.DataFrame:
    """Return the per-location (thread) total for ``metric``.

    Sums the exclusive value over all call-tree nodes per thread location, so
    each row is one thread's whole-program total — the input for load-imbalance
    distributions. Locations are labelled by joining against the system tree.

    Returns
    -------
    pl.DataFrame
        Columns: ``run, node, process, thread, value`` (one row per thread).

    """

    def build() -> pl.DataFrame:
        exp = open_experiment(run, which)
        dump = exp.dump(metrics=(metric,), cnodes="all", threads="all")
        per_loc = dump.group_by("thread_id").agg(pl.col("value").sum().alias("value"))
        system = exp.system_tree.with_row_index("thread_id")
        joined = per_loc.cast({"thread_id": pl.UInt32}).join(
            system, on="thread_id", how="inner"
        )
        return joined.with_columns(pl.lit(run.name).alias("run")).select(
            "run", "node", "process", "thread", "value"
        )

    return _cached(cache, run, f"loc_{metric}", which, build)
