# cube-factor-analysis

Differential factor analysis of CUBE / Scalasca run groups, built on
[pycubetools](https://github.com/caschb/pycubetools).

Given a set of profiled runs whose directory names encode a configuration as
`<ranks>x<threads>` (e.g. `32x4`), this tool treats the run attributes (ranks,
threads, nodes, cores) as **factors** and produces a graphical + tabular report
describing how performance metrics change as the factors vary. The built-in
example is a strong-scaling MPI/OpenMP balance sweep where `ranks × threads` is
held constant.

## Concepts

A few terms recur throughout the tool and the generated report:

- **Run** — a single CUBE experiment: a directory named `<ranks>x<threads>`
  containing a `.cubex` profile. The name encodes the MPI ranks and the OpenMP
  threads per rank, so `32x4` is 32 ranks × 4 threads = 128 total threads.
- **Factor** — an axis along which runs vary (`ranks`, `threads`, `nodes`,
  `cores`). A group has one **primary factor** (the x-axis of every plot) and an
  optional **complement factor** (e.g. `threads` opposite `ranks`).
- **Run group** — a set of runs analysed together, with a chosen primary factor
  and a **baseline** run that differential comparisons are measured against.
- **Per-thread mean** — the unit of comparison across configurations. Every
  metric total is divided by the run's total thread count (`ranks × threads`).
  Raw program totals are not comparable when the rank/thread split differs, so
  dividing by the thread count gives a per-thread figure that is. Almost every
  table and plot in the report is expressed this way.

## Input layout

Point `--root` at a directory of per-run subdirectories. Each run directory is
named `<ranks>x<threads>` and holds the CubeLib profile(s):

```
runs/
├── 16x8/
│   └── scout.cubex
├── 32x4/
│   ├── scout.cubex
│   └── trace.cubex
└── 64x2/
    └── scout.cubex
```

Directories whose names don't match `<ranks>x<threads>`, or that lack the
requested profile, are skipped. Two profile sources are supported, selected with
`--which`:

- `scout` (default) — the SCOUT trace-analysis summary (`scout.cubex`).
- `trace` — the full trace profile (`trace.cubex`).

## Run groups (`groups.toml`)

By default every discovered run is analysed as a single sweep (a group named
`ranks-vs-threads`, primary factor `ranks`, complement `threads`). To analyse a
specific subset, or to override the axis or baseline, define **named groups** in
a TOML file and select one with `--group`:

```toml
# groups.toml
[groups.full-sweep]
x_factor = "ranks"
complement_factor = "threads"
baseline = "32x4"

[groups.mpi-heavy]
runs = ["16x8", "32x4", "64x2", "128x1"]
x_factor = "ranks"
complement_factor = "threads"
baseline = "32x4"
```

Each `[groups.<name>]` table accepts these keys, all optional:

| Key | Meaning | Default |
|---|---|---|
| `runs` | List of run directory names to include | every discovered run |
| `x_factor` | `Run` attribute used as the primary axis | `"ranks"` |
| `complement_factor` | Secondary axis label (e.g. `"threads"`) | none |
| `baseline` | Run name used as the comparison baseline | fastest by wallclock |

Runs listed in `runs` but not found under `--root` are ignored. Each group is
written to its own `output/<group>/` directory.

```bash
uv run cube-factor-analysis \
    --root ../tea_leaf_data/runs \
    --groups-file groups.toml \
    --group mpi-heavy
```

## What it produces

A self-contained report per run group under `output/<group>/`:

- `report.html` — narrative report with embedded figures (5 numbered sections
  plus a full-metric appendix)
- `report.md` — a slimmer Markdown sibling of the same report
- `figures/` — the PNG figures listed below
- `tables/` — every table exported as CSV

### Analyses

Each analysis pairs a computation (in `diff_engine.py`) with a table and/or
figure. All time values are per-thread means in seconds unless noted.

| Analysis | What it measures | Table | Figure |
|---|---|---|---|
| Configuration overview | ranks / threads / nodes / total threads per run | `overview.csv` | — |
| Scaling | **configuration speedup** (baseline wallclock ÷ run wallclock) and efficiency (normalised to the best run) | `scaling.csv` | `wallclock_scaling.png` |
| Time breakdown | per-thread mean seconds split by region class (COMP / MPI / OMP_SYNC / INIT) | `time_breakdown.csv` | `time_breakdown.png` |
| Metric matrix | per-thread mean of every curated SCOUT metric, one column per run | `metric_matrix.csv` | `waitstate_heatmap.png` |
| Baseline deltas | absolute and percent change of each metric versus the baseline | `baseline_deltas.csv` | — |
| Metric trends | highlighted wait-state metrics versus the primary factor | — | `metric_trends.png` |
| Load imbalance | per-thread time distribution and the imbalance factor per run | `imbalance.csv` | `imbalance.png` |
| Routine diff | the top-15 routines whose per-thread time changed most between the extreme configurations | `routine_diff.csv` | `routine_diff.png` |

Note that because `ranks × threads` (and therefore total cores) is held constant
across the example sweep, "scaling" here is *configuration* speedup — how much
faster one rank/thread balance is than another — not classic strong scaling
where the core count grows.

### Figures

- `wallclock_scaling.png` — wallclock bars (baseline highlighted) with an
  overlaid speedup-vs-baseline line.
- `time_breakdown.png` — stacked bars of per-thread mean time by region class.
- `waitstate_heatmap.png` — metrics (rows) across runs (columns), each row
  normalised to its own maximum so otherwise incomparable metrics share a scale.
- `metric_trends.png` — line plot of the clearest differential metrics
  (`omp_ibarrier_wait`, `mpi_wait_nxn`, `critical_imbalance_impact`,
  `delay_ompidle`) versus the primary factor.
- `imbalance.png` — boxplot of the per-thread time distribution per run, with the
  imbalance factor overlaid as a line.
- `routine_diff.png` — horizontal bars of the largest per-routine time changes
  between the first and last run in the group, coloured by region class.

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
used (until that resolves, the first run by primary factor stands in). Extraction
results are cached to `output/.cache/*.parquet` keyed by the run, extraction
kind, and the profile's modification time, so re-runs regenerate the report in
seconds.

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

### Region classification

The SCOUT metric tree has no computation/MPI/OpenMP category hierarchy, so the
time breakdown is recovered by classifying call-tree region names:

- `MPI_Init` / `MPI_Finalize` → **INIT**
- other `MPI_*` regions → **MPI**
- `!$omp` regions that are barriers, critical, atomic, ordered, taskwait, or
  flush constructs → **OMP_SYNC**
- everything else, including OpenMP worksharing bodies (`!$omp do` / `parallel`),
  which is the actual computation → **COMP**

### Metric families

The metric matrix and heatmap report a curated set of SCOUT wait-state and
critical-path metrics, grouped into families:

- **MPI point-to-point waits** — late-sender / late-receiver costs
- **MPI collective waits** — barrier, N×N, early-reduce, late-broadcast
- **OMP synchronisation** — implicit/explicit barrier waits, lock contention
- **OMP management** — fork and management overhead
- **Critical path** — critical-path time and imbalance impact
- **Delay costs** — propagated delay from late senders/receivers and barriers

### Program totals and imbalance

Program totals are the sum of exclusive, thread-aggregated values over all
call-tree nodes, divided by the thread count to give the per-thread mean. The
**imbalance factor** is the across-thread maximum divided by the mean: 1.0 is
perfectly balanced, and higher values mean some threads do more work than others.

## Development

```bash
uv run ruff check .   # lint
uv run ruff format .  # format
uv run ty check       # type check
uv run pytest         # unit tests (no CubeLib / .cubex required)
```
