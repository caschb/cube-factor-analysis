# cube-factor-analysis

Differential factor analysis of CUBE / Scalasca run groups, built on
[pycubetools](https://github.com/caschb/pycubetools).

Given a set of profiled runs whose directory names encode a configuration as
`<ranks>x<threads>` (e.g. `32x4`), this tool treats the run attributes (ranks,
threads, nodes, cores) as **factors** and produces a graphical + tabular report
describing how performance metrics change as the factors vary. The built-in
example is a strong-scaling MPI/OpenMP balance sweep where `ranks × threads` is
held constant.

## What it produces

A self-contained report per run group (`output/<group>/`):

- `report.html` / `report.md` — narrative report with embedded figures
- `figures/` — wallclock & configuration speedup, time breakdown by region
  class (computation / MPI / OpenMP-sync / init), metric trend lines,
  row-normalised metric heatmap, across-thread load-imbalance range, and a
  top-routine difference chart between the extreme configurations
- `tables/` — every table as CSV (overview, scaling, breakdown, full metric
  matrix, baseline deltas, imbalance, routine diff)

## Usage

```bash
uv sync

uv run cube-factor-analysis \
    --root ../tea_leaf_data/runs \
    --cube-install ../cube-install \
    --baseline 32x4
```

The CubeLib prefix is resolved from `--cube-install`, then `$CUBE_INSTALL_DIR`,
then a built-in default. With no `--baseline`, the fastest run by wallclock is
used. Extraction results are cached to `output/.cache/*.parquet` keyed by the
profile's modification time, so re-runs regenerate the report in seconds.

### Options

| Flag | Meaning |
|---|---|
| `--root` | Directory of `<ranks>x<threads>` run subdirectories (required) |
| `--groups-file` | TOML file defining named groups (see `groups.toml`) |
| `--group` | Which group to analyse (default: all runs as one sweep) |
| `--baseline` | Baseline run name (default: fastest by wallclock) |
| `--which` | `scout` (default) or `trace` profile |
| `--cube-install` | CubeLib install prefix containing `bin/cube_info` |
| `--out` | Output root (default: `./output`) |
| `--no-cache` | Disable the parquet extraction cache |

## How metrics are derived

The SCOUT metric tree has no computation/MPI/OpenMP category hierarchy, so the
time breakdown is recovered by classifying call-tree region names: OpenMP
worksharing bodies (`!$omp do`/`parallel`) count as computation, while barriers
and lock constructs count as synchronisation. Program totals are read from the
root (whole-program) value reported by `cube_info`, divided by the thread count
to give a per-thread mean that is comparable across configurations.

## Development

```bash
uv run ruff check .   # lint
uv run ruff format .  # format
uv run ty check       # type check
uv run pytest         # unit tests (no CubeLib / .cubex required)
```
