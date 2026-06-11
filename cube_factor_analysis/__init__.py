"""Differential factor analysis of CUBE/Scalasca run groups.

This package ingests groups of CUBE ``.cubex`` profiles, models run attributes
(ranks, threads, nodes, cores) as *factors*, and produces graphical and tabular
differential analyses describing how performance metrics shift as the factors
change. The built-in example is a strong-scaling MPI/OpenMP balance sweep.
"""

from __future__ import annotations

from cube_factor_analysis.runs import Factor, Run, RunGroup

__all__ = ["Factor", "Run", "RunGroup"]
