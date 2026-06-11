"""Unit tests for pure logic that needs no CubeLib or .cubex files."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cube_factor_analysis import report
from cube_factor_analysis.diff_engine import baseline_deltas
from cube_factor_analysis.extract import classify_region
from cube_factor_analysis.runs import (
    Factor,
    Run,
    RunGroup,
    default_group,
    discover_runs,
    parse_run_name,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("MPI_Init", "INIT"),
        ("MPI_Finalize", "INIT"),
        ("MPI_Allreduce", "MPI"),
        ("MPI_Waitall", "MPI"),
        ("!$omp implicit barrier @tea_leaf_cg.f90:64", "OMP_SYNC"),
        ("!$omp critical @x.f90:1", "OMP_SYNC"),
        ("!$omp do @tea_leaf_cg.f90:187", "COMP"),
        ("!$omp parallel @tea_leaf.f90:45", "COMP"),
        ("tea_module::tea_init_comms", "COMP"),
        ("", "COMP"),
    ],
)
def test_classify_region(name: str, expected: str) -> None:
    assert classify_region(name) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("32x4", (32, 4)),
        ("2x64", (2, 64)),
        ("128x1", (128, 1)),
        ("scout", None),
        ("32-4", None),
        ("32x", None),
    ],
)
def test_parse_run_name(name: str, expected: tuple[int, int] | None) -> None:
    assert parse_run_name(name) == expected


def test_run_derived_properties() -> None:
    run = Run(name="32x4", path=Path("/runs/32x4"), ranks=32, threads=4)
    assert run.threads_total == 128
    assert run.cores == 128
    assert run.nodes == 2
    assert run.scout_path == Path("/runs/32x4/scout.cubex")
    assert run.cubex("trace") == Path("/runs/32x4/trace.cubex")
    with pytest.raises(ValueError, match="Unknown profile source"):
        run.cubex("bogus")


def test_factor_value_and_ordering() -> None:
    runs = [
        Run("8x16", Path("/r/8x16"), 8, 16),
        Run("2x64", Path("/r/2x64"), 2, 64),
        Run("32x4", Path("/r/32x4"), 32, 4),
    ]
    group = RunGroup("g", runs, Factor("ranks", "ranks"))
    assert [r.name for r in group.runs] == ["2x64", "8x16", "32x4"]
    assert group.baseline.name == "2x64"  # first by factor until set explicitly


def _toy_group() -> tuple[RunGroup, pl.DataFrame]:
    runs = [
        Run("2x64", Path("/r/2x64"), 2, 64),
        Run("4x32", Path("/r/4x32"), 4, 32),
    ]
    group = default_group(runs, baseline_name="2x64")
    matrix = pl.DataFrame(
        {
            "metric": ["time", "mpi"],
            "2x64": [100.0, 0.0],
            "4x32": [150.0, 5.0],
        }
    )
    return group, matrix


def test_baseline_deltas_absolute_and_percent() -> None:
    group, matrix = _toy_group()
    deltas = baseline_deltas(group, matrix)
    row = deltas.filter(pl.col("metric") == "time").to_dicts()[0]
    assert row["2x64_baseline"] == 100.0
    assert row["4x32_abs"] == 50.0
    assert row["4x32_pct"] == pytest.approx(50.0)
    # Division by a zero baseline yields a null percent, not an error.
    zero_row = deltas.filter(pl.col("metric") == "mpi").to_dicts()[0]
    assert zero_row["4x32_pct"] is None


def test_set_baseline_rejects_foreign_run() -> None:
    group, _ = _toy_group()
    outsider = Run("99x1", Path("/r/99x1"), 99, 1)
    with pytest.raises(ValueError, match="not a member"):
        group.set_baseline(outsider)


def test_discover_runs(tmp_path: Path) -> None:
    for name in ("2x64", "16x8", "notarun"):
        (tmp_path / name).mkdir()
    # Only two of the three directories get a scout profile.
    (tmp_path / "2x64" / "scout.cubex").touch()
    (tmp_path / "16x8" / "scout.cubex").touch()
    (tmp_path / "notarun" / "scout.cubex").touch()

    runs = discover_runs(tmp_path)
    assert [r.name for r in runs] == ["2x64", "16x8"]  # sorted by ranks, name filtered


def test_discover_runs_requires_profile(tmp_path: Path) -> None:
    (tmp_path / "2x64").mkdir()  # no scout.cubex inside
    with pytest.raises(FileNotFoundError):
        discover_runs(tmp_path)


def test_table_formatting() -> None:
    df = pl.DataFrame({"metric": ["a"], "v": [0.00001234], "n": [None]})
    md = report._to_markdown(df)
    assert "| metric | v | n |" in md
    assert "1.23e-05" in md  # tiny float rendered in scientific notation
    html = report._to_html(df)
    assert "<table>" in html
    assert "<td>a</td>" in html
