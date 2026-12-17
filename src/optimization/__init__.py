"""
Pakiet optymalizacji lokalizacji i obsady baz ratunkowych GOPR (Simulation-Optimization).

Moduły:
- `models.py`: konfiguracja `SAConfig`, struktury metryk i wyniku (`OptimizationResult`, `StepRecord`).
- `evaluator.py`: `AllocationObjectiveEvaluator` (ewaluacja CRN z memoizacją i wspólnym grafem).
- `neighborhood.py`: `FeasibleNeighborhoodExplorer` (generator i 4 operatory sąsiedztwa w budżecie).
- `base_optimizer.py`: `SimulatedAnnealingOptimizer` (pętla Symulowanego Wyżarzania).
- `reporting.py`: `OptimizationExporter` i `OptimizationPlotter` (JSON, CSV, wykres `convergence.png`).
- `cli.py`: interfejs linii poleceń (`python -m src.optimization` / `experiments/run_optimization.py`).
"""

from src.optimization.base_optimizer import SimulatedAnnealingOptimizer
from src.optimization.evaluator import (
    AllocationObjectiveEvaluator,
    default_objective_fitness,
    resolve_optimizer_routing,
)
from src.optimization.models import (
    AllocationDict,
    AllocationKey,
    EvaluationMetrics,
    FitnessFunction,
    OptimizationResult,
    SAConfig,
    StepRecord,
    apply_budget_overrides,
    canonical_allocation_key,
    normalize_allocation_dict,
)
from src.optimization.neighborhood import FeasibleNeighborhoodExplorer
from src.optimization.reporting import OptimizationExporter, OptimizationPlotter

__all__ = [
    "AllocationDict",
    "AllocationKey",
    "FitnessFunction",
    "SAConfig",
    "EvaluationMetrics",
    "StepRecord",
    "OptimizationResult",
    "AllocationObjectiveEvaluator",
    "FeasibleNeighborhoodExplorer",
    "SimulatedAnnealingOptimizer",
    "OptimizationExporter",
    "OptimizationPlotter",
    "normalize_allocation_dict",
    "canonical_allocation_key",
    "apply_budget_overrides",
    "default_objective_fitness",
    "resolve_optimizer_routing",
]
