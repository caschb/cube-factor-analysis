"""Command-line entry point for cube-factor-analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from cube_factor_analysis import config
from cube_factor_analysis import diff_engine as de
from cube_factor_analysis.report import build_report
from cube_factor_analysis.runs import default_group, discover_runs, load_groups


def _build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="cube-factor-analysis",
        description="Differential factor analysis of CUBE/Scalasca run groups.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory containing per-run subdirectories named <ranks>x<threads>.",
    )
    parser.add_argument(
        "--groups-file",
        type=Path,
        default=None,
        help="Optional TOML file defining named run groups (see runs.load_groups).",
    )
    parser.add_argument(
        "--group",
        default=None,
        help="Name of the group to analyse (default: all runs as one sweep).",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="Run name to use as baseline (default: fastest by wallclock).",
    )
    parser.add_argument(
        "--which",
        choices=("scout", "trace"),
        default="scout",
        help="Profile file to analyse (default: scout).",
    )
    parser.add_argument(
        "--cube-install",
        type=Path,
        default=None,
        help="CubeLib install prefix (containing bin/cube_info).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("output"),
        help="Output directory root (default: ./output).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable the parquet extraction cache.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the analysis CLI; return a process exit code."""
    args = _build_parser().parse_args(argv)

    config.resolve_cube(args.cube_install)
    cache = None if args.no_cache else config.cache_dir(args.out)

    runs = discover_runs(args.root, which=args.which)
    print(f"Discovered {len(runs)} runs: {', '.join(r.name for r in runs)}")

    if args.groups_file is not None:
        groups = load_groups(args.groups_file, runs)
        if args.group is None:
            args.group = next(iter(groups))
        group = groups[args.group]
    else:
        group = default_group(runs, baseline_name=args.baseline)

    if args.baseline is not None:
        group.set_baseline(group.run_by_name(args.baseline))
    elif args.groups_file is None:
        group.set_baseline(de.fastest_run(group, args.which, cache))

    out_dir = config.output_dir(args.out, group.name)
    print(f"Analysing group '{group.name}' (baseline {group.baseline.name})…")
    report = build_report(group, out_dir, which=args.which, cache=cache)
    print(f"Report written to {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
