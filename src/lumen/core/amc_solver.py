"""Backwards-compatibility re-export for amc_solver -> amc_engine."""

from .amc_engine import (
    AMCEngine,
    AbsorbingMarkovChainSolver,
    AMCTrajectoryEvaluation,
)

__all__ = [
    "AMCEngine",
    "AbsorbingMarkovChainSolver",
    "AMCTrajectoryEvaluation",
]
