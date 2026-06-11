"""Run model, factor abstraction, and directory discovery.

A :class:`Run` is a single CUBE experiment directory whose name encodes the
configuration as ``<ranks>x<threads>``. A :class:`Factor` names an axis along
which runs vary (e.g. ``ranks``); a :class:`RunGroup` bundles a set of runs with
a chosen primary factor, optional complementary factor, and a baseline run for
differential comparisons.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

#: Directory-name pattern: ``<ranks>x<threads>`` (e.g. ``32x4``).
_RUN_NAME_RE = re.compile(r"^(\d+)x(\d+)$")

#: Default number of nodes when not otherwise specified.
DEFAULT_NODES = 2


@dataclass(frozen=True)
class Run:
    """A single CUBE experiment directory.

    Parameters
    ----------
    name
        Directory name, e.g. ``"32x4"``.
    path
        Absolute path to the run directory.
    ranks
        Number of MPI ranks (processes).
    threads
        OpenMP threads per rank.
    nodes
        Number of compute nodes the run used.

    """

    name: str
    path: Path
    ranks: int
    threads: int
    nodes: int = DEFAULT_NODES

    @property
    def threads_total(self) -> int:
        """Total number of threads (``ranks * threads``)."""
        return self.ranks * self.threads

    @property
    def cores(self) -> int:
        """Total cores used; equal to :attr:`threads_total` for these runs."""
        return self.threads_total

    @property
    def scout_path(self) -> Path:
        """Path to the SCOUT trace-analysis summary profile."""
        return self.path / "scout.cubex"

    @property
    def trace_path(self) -> Path:
        """Path to the full trace profile."""
        return self.path / "trace.cubex"

    def cubex(self, which: str = "scout") -> Path:
        """Return the profile path for ``which`` in ``{"scout", "trace"}``."""
        if which == "scout":
            return self.scout_path
        if which == "trace":
            return self.trace_path
        msg = f"Unknown profile source {which!r}; expected 'scout' or 'trace'."
        raise ValueError(msg)


@dataclass(frozen=True)
class Factor:
    """An axis along which runs vary.

    Parameters
    ----------
    name
        Human-readable label, e.g. ``"ranks"``.
    attr
        Name of the :class:`Run` attribute holding the factor value.
    log2
        Whether the factor is best displayed on a base-2 log axis.

    """

    name: str
    attr: str
    log2: bool = True

    def value(self, run: Run) -> int:
        """Return this factor's value for ``run``."""
        return int(getattr(run, self.attr))


@dataclass
class RunGroup:
    """A named collection of runs analysed together.

    Parameters
    ----------
    name
        Group identifier, used for output directory naming.
    runs
        Runs in the group, sorted by the primary factor.
    x_factor
        Primary factor varied across the group (the x-axis).
    complement_factor
        Optional secondary factor (e.g. ``threads`` opposite ``ranks``).
    baseline
        Reference run for differential comparisons.

    """

    name: str
    runs: list[Run]
    x_factor: Factor
    complement_factor: Factor | None = None
    baseline: Run = field(init=False)
    _baseline_name: str | None = None

    def __post_init__(self) -> None:
        """Resolve the baseline run (explicit name or fastest by wallclock)."""
        self.runs = sorted(self.runs, key=self.x_factor.value)
        if self._baseline_name is not None:
            self.baseline = self.run_by_name(self._baseline_name)
        else:
            # Default baseline chosen later by the caller (needs wallclock);
            # fall back to the first run so the group is always valid.
            self.baseline = self.runs[0]

    def run_by_name(self, name: str) -> Run:
        """Return the run with directory ``name`` or raise ``KeyError``."""
        for run in self.runs:
            if run.name == name:
                return run
        msg = f"No run named {name!r} in group {self.name!r}."
        raise KeyError(msg)

    def set_baseline(self, run: Run) -> None:
        """Set the baseline run used for differential comparisons."""
        if run not in self.runs:
            msg = f"Baseline {run.name!r} is not a member of group {self.name!r}."
            raise ValueError(msg)
        self.baseline = run


def parse_run_name(name: str) -> tuple[int, int] | None:
    """Parse ``<ranks>x<threads>`` into ``(ranks, threads)`` or ``None``."""
    match = _RUN_NAME_RE.match(name)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def discover_runs(root: Path, *, nodes: int = DEFAULT_NODES, which: str = "scout") -> list[Run]:
    """Discover runs under ``root``.

    A directory qualifies when its name matches ``<ranks>x<threads>`` and it
    contains the requested profile file.

    Parameters
    ----------
    root
        Directory containing per-run subdirectories.
    nodes
        Node count to record on each run.
    which
        Profile file that must be present (``"scout"`` or ``"trace"``).

    Returns
    -------
    list[Run]
        Runs sorted by rank count.

    """
    root = Path(root)
    if not root.is_dir():
        msg = f"Run root {root} is not a directory."
        raise NotADirectoryError(msg)

    runs: list[Run] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        parsed = parse_run_name(child.name)
        if parsed is None:
            continue
        ranks, threads = parsed
        run = Run(name=child.name, path=child, ranks=ranks, threads=threads, nodes=nodes)
        if not run.cubex(which).exists():
            continue
        runs.append(run)

    if not runs:
        msg = f"No runs with a {which}.cubex profile found under {root}."
        raise FileNotFoundError(msg)
    return sorted(runs, key=lambda r: r.ranks)


def default_group(runs: list[Run], *, baseline_name: str | None = None) -> RunGroup:
    """Build the default single-sweep group from ``runs``.

    The primary factor is ``ranks`` and the complement is ``threads``.
    """
    return RunGroup(
        name="ranks-vs-threads",
        runs=runs,
        x_factor=Factor("ranks", "ranks"),
        complement_factor=Factor("threads", "threads"),
        _baseline_name=baseline_name,
    )


def load_groups(toml_path: Path, runs: list[Run]) -> dict[str, RunGroup]:
    """Load named run groups from a TOML file.

    The file format is::

        [groups.my-sweep]
        runs = ["2x64", "4x32", "8x16"]   # omit for all discovered runs
        x_factor = "ranks"                # attribute name on Run
        complement_factor = "threads"     # optional
        baseline = "8x16"                 # optional

    Runs absent from ``runs`` are ignored.
    """
    by_name = {run.name: run for run in runs}
    with toml_path.open("rb") as handle:
        data = tomllib.load(handle)

    groups: dict[str, RunGroup] = {}
    for name, spec in data.get("groups", {}).items():
        selected = (
            [by_name[n] for n in spec["runs"] if n in by_name] if "runs" in spec else list(runs)
        )
        if not selected:
            continue
        x_attr = spec.get("x_factor", "ranks")
        comp_attr = spec.get("complement_factor")
        groups[name] = RunGroup(
            name=name,
            runs=selected,
            x_factor=Factor(x_attr, x_attr),
            complement_factor=Factor(comp_attr, comp_attr) if comp_attr else None,
            _baseline_name=spec.get("baseline"),
        )
    return groups
