"""
Pakiet kampanii eksperymentalnej Monte Carlo dla symulatora akcji ratunkowych GOPR.

Struktura:
- framework.py: abstrakcje strategii (FitnessEvaluator, MetricSpec, AllocationProvider,
  ExperimentVariant, ExperimentScenario, MonteCarloRunner).
- reporting.py: eksport wyników (JSON/CSV) oraz generowanie wykresów PNG (matplotlib Agg).
- run_experiments.py: główny skrypt CLI z 3 scenariuszami porównawczymi do raportu końcowego.
"""

from experiments.framework import (
    AllocationProvider,
    DefaultFitnessEvaluator,
    ExperimentResult,
    ExperimentScenario,
    ExperimentVariant,
    FitnessFunction,
    JsonAllocationProvider,
    MetricSpec,
    MetricStats,
    MonteCarloRunner,
    RandomBudgetAllocationProvider,
    StaticAllocationProvider,
    VariantSummary,
    build_default_metrics,
    compute_metric_stats,
    recompute_fitness_from_raw,
)

__all__ = [
    "AllocationProvider",
    "FitnessFunction",
    "DefaultFitnessEvaluator",
    "MetricSpec",
    "MetricStats",
    "VariantSummary",
    "ExperimentResult",
    "ExperimentVariant",
    "ExperimentScenario",
    "StaticAllocationProvider",
    "RandomBudgetAllocationProvider",
    "JsonAllocationProvider",
    "MonteCarloRunner",
    "build_default_metrics",
    "compute_metric_stats",
    "recompute_fitness_from_raw",
]
