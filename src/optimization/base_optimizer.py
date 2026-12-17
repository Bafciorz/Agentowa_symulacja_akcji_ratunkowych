"""
Orkiestrator algorytmu Symulowanego Wyżarzania (SimulatedAnnealingOptimizer) dla wyboru
lokalizacji i obsady baz ratunkowych GOPR.

Struktura pakietu `src/optimization/`:
- `models.py`: konfiguracja `SAConfig`, struktury metryk i wyniku (`OptimizationResult`, `StepRecord`).
- `evaluator.py`: `AllocationObjectiveEvaluator` (ewaluacja DES/ABM z Common Random Numbers i cache'em).
- `neighborhood.py`: `FeasibleNeighborhoodExplorer` (losowanie startowe + 4 operatory sąsiedztwa).
- `base_optimizer.py`: główna pętla `SimulatedAnnealingOptimizer` (kryterium Metropolisa i chłodzenie).

Źródło:
- Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by Simulated Annealing.
  Science, 220(4598), 671–680.
"""

import math
from pathlib import Path
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np

from src.core.base import RescueBase, RescueBaseCatalog
from src.core.config import SimulationConfig
from src.metrics.simulation_runner import BenchmarkDataset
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
from src.routing.routing_interface import AbstractRoutingService


class SimulatedAnnealingOptimizer:
    """
    Optymalizator lokalizacji i obsady baz GOPR metodą Symulowanego Wyżarzania (SA).

    Łączy:
    - `AllocationObjectiveEvaluator` (ewaluacja DES/ABM z Common Random Numbers i memoizacją),
    - `FeasibleNeighborhoodExplorer` (4 operatory sąsiedztwa zachowujące budżet i więzy baz),
    - kryterium akceptacji Metropolisa P(accept) = exp(-delta_J / T) oraz chłodzenie geometryczne.
    """

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        sa_config: Optional[SAConfig] = None,
        catalog: Optional[RescueBaseCatalog] = None,
        routing_service: Optional[AbstractRoutingService] = None,
        graph: Optional[nx.DiGraph] = None,
        use_light_graph: bool = False,
        graph_pkl: Optional[Union[str, Path]] = None,
        fitness_fn: Optional[FitnessFunction] = None,
        datasets: Optional[Sequence[BenchmarkDataset]] = None,
        verbose: bool = False,
    ):
        self.sa_config: SAConfig = sa_config or SAConfig()
        raw_cfg = config or SimulationConfig.load_default()
        self.config: SimulationConfig = apply_budget_overrides(
            raw_cfg,
            max_active_bases=self.sa_config.max_active_bases,
            professionals=self.sa_config.professionals_budget,
            volunteers=self.sa_config.volunteers_budget,
            quads=self.sa_config.quads_budget,
        )
        self.catalog: RescueBaseCatalog = catalog or self.config.load_base_catalog()
        self.verbose: bool = bool(verbose)

        routing, sampler_graph = resolve_optimizer_routing(
            config=self.config,
            catalog=self.catalog,
            use_light_graph=use_light_graph,
            graph_pkl=graph_pkl,
            routing_service=routing_service,
            graph=graph,
        )
        self.routing_service: AbstractRoutingService = routing
        self.sampler_graph: Optional[nx.DiGraph] = sampler_graph

        self.explorer = FeasibleNeighborhoodExplorer(
            catalog=self.catalog,
            config=self.config,
            min_active_bases=self.sa_config.min_active_bases,
            prefer_pair_transfers=self.sa_config.prefer_pair_transfers,
            operator_weights=(
                self.sa_config.weight_transfer,
                self.sa_config.weight_swap_roles,
                self.sa_config.weight_relocate_base,
                self.sa_config.weight_split_merge,
            ),
            patrol_profile=self.sa_config.patrol_profile,
        )

        self.evaluator = AllocationObjectiveEvaluator(
            config=self.config,
            catalog=self.catalog,
            routing_service=self.routing_service,
            sampler_graph=self.sampler_graph,
            datasets=datasets,
            train_replications=self.sa_config.train_replications,
            num_incidents=self.sa_config.num_incidents,
            train_base_seed=self.sa_config.train_base_seed,
            weather_profile=self.sa_config.weather_profile,
            patrol_profile=self.sa_config.patrol_profile,
            fitness_fn=fitness_fn,
            fixed_cost_weight=self.sa_config.fixed_cost_weight,
            peak_mean_min=self.sa_config.peak_mean_min,
            off_peak_mean_min=self.sa_config.off_peak_mean_min,
        )

    def _evaluate_status_quo_if_compatible(self) -> Tuple[Optional[AllocationDict], Optional[EvaluationMetrics]]:
        """
        Ocenia układ odniesienia Status Quo, jeśli jego obsada jest zgodna z bieżącym budżetem
        (np. status_quo_allocation dla modelu pieszego lub status_quo_quads_allocation dla quadów).
        """
        candidates_sq: List[Dict[str, Dict[str, int]]] = []
        if self.config.staffing.status_quo_allocation:
            candidates_sq.append(self.config.staffing.status_quo_allocation)
        if self.config.staffing.status_quo_quads_allocation:
            candidates_sq.append(self.config.staffing.status_quo_quads_allocation)

        for raw_sq in candidates_sq:
            sq_norm = normalize_allocation_dict(raw_sq)
            if not self.explorer.validate_allocation_dict(sq_norm):
                metrics = self.evaluator.evaluate(sq_norm, validate_budget=True, use_cache=True)
                return sq_norm, metrics
        return None, None

    def _select_initial_state(
        self,
        rng: np.random.Generator,
        sq_alloc: Optional[AllocationDict],
        sq_metrics: Optional[EvaluationMetrics],
    ) -> Tuple[AllocationDict, EvaluationMetrics]:
        mode = self.sa_config.start_mode
        if mode == "status_quo" and sq_alloc is not None and sq_metrics is not None:
            return sq_alloc, sq_metrics

        count = 1 if mode == "random" else self.sa_config.initial_random_candidates
        best_init_alloc: Optional[AllocationDict] = None
        best_init_metrics: Optional[EvaluationMetrics] = None

        for _ in range(max(1, count)):
            cand_alloc = self.explorer.random_feasible_allocation(rng)
            cand_metrics = self.evaluator.evaluate(cand_alloc)
            if best_init_metrics is None or cand_metrics.mean_J < best_init_metrics.mean_J:
                best_init_alloc = cand_alloc
                best_init_metrics = cand_metrics

        assert best_init_alloc is not None and best_init_metrics is not None
        return best_init_alloc, best_init_metrics

    def optimize(
        self,
        initial_allocation: Optional[Union[Sequence[RescueBase], Mapping[str, Mapping[str, int]]]] = None,
    ) -> OptimizationResult:
        """
        Uruchamia pętlę Symulowanego Wyżarzania i zwraca kompletny obiekt `OptimizationResult`.
        """
        t_start = time.perf_counter()
        rng = np.random.default_rng(self.sa_config.optimizer_seed)

        sq_alloc, sq_metrics = self._evaluate_status_quo_if_compatible()

        if initial_allocation is not None:
            init_alloc = normalize_allocation_dict(initial_allocation)
            violations = self.explorer.validate_allocation_dict(init_alloc)
            if violations:
                raise ValueError(
                    "Przekazana alokacja początkowa jest niedopuszczalna: " + "; ".join(violations)
                )
            init_metrics = self.evaluator.evaluate(init_alloc)
        else:
            init_alloc, init_metrics = self._select_initial_state(rng, sq_alloc, sq_metrics)

        current_alloc: AllocationDict = {bid: dict(s) for bid, s in init_alloc.items()}
        current_metrics: EvaluationMetrics = init_metrics

        best_alloc: AllocationDict = {bid: dict(s) for bid, s in current_alloc.items()}
        best_metrics: EvaluationMetrics = current_metrics

        if self.verbose:
            sq_str = f"{sq_metrics.mean_J:.2f}" if sq_metrics is not None else "n/d"
            print(
                f"[SA START] init_J={init_metrics.mean_J:.2f} | status_quo_J={sq_str} | "
                f"iter={self.sa_config.iterations} | M={len(self.evaluator.datasets)} replikacji CRN"
            )

        history: List[StepRecord] = []
        steps_since_best = 0

        for step in range(1, self.sa_config.iterations + 1):
            temp = self.sa_config.temperature_at(step - 1)
            cand_alloc, op_name = self.explorer.propose_neighbor(current_alloc, rng)
            cand_metrics = self.evaluator.evaluate(cand_alloc)

            delta_j = cand_metrics.mean_J - current_metrics.mean_J
            if delta_j <= 0.0:
                accepted = True
            else:
                accept_prob = math.exp(-delta_j / max(temp, 1e-9))
                accepted = bool(rng.random() < accept_prob)

            if accepted:
                current_alloc = cand_alloc
                current_metrics = cand_metrics

            is_new_best = cand_metrics.mean_J < (best_metrics.mean_J - 1e-9)
            if is_new_best:
                best_alloc = {bid: dict(s) for bid, s in cand_alloc.items()}
                best_metrics = cand_metrics
                current_alloc = {bid: dict(s) for bid, s in cand_alloc.items()}
                current_metrics = cand_metrics
                steps_since_best = 0
            else:
                steps_since_best += 1

            recentered = False
            if (
                self.sa_config.stagnation_limit > 0
                and steps_since_best >= self.sa_config.stagnation_limit
            ):
                current_alloc = {bid: dict(s) for bid, s in best_alloc.items()}
                current_metrics = best_metrics
                steps_since_best = 0
                recentered = True

            history.append(
                StepRecord(
                    iteration=step,
                    operator=op_name,
                    temperature=temp,
                    candidate_J=cand_metrics.mean_J,
                    current_J=current_metrics.mean_J,
                    best_J=best_metrics.mean_J,
                    accepted=accepted,
                    is_new_best=is_new_best,
                    from_cache=cand_metrics.from_cache,
                    recentered_to_best=recentered,
                )
            )

            if self.verbose and (is_new_best or step == 1 or step == self.sa_config.iterations or step % 10 == 0):
                flag = " *NEW BEST*" if is_new_best else ""
                print(
                    f"[SA {step:3d}/{self.sa_config.iterations}] T={temp:5.2f} | op={op_name:<20s} | "
                    f"cand={cand_metrics.mean_J:6.2f} | curr={current_metrics.mean_J:6.2f} | "
                    f"best={best_metrics.mean_J:6.2f}{flag}"
                )

        elapsed = time.perf_counter() - t_start
        best_bases = self.evaluator.build_bases(best_alloc, validate_budget=True)
        graph_mode = "terrain_dem_pkl" if self.sampler_graph is not None else "gorce_trails_12_nodes"

        return OptimizationResult(
            best_bases=best_bases,
            best_allocation=best_alloc,
            best_metrics=best_metrics,
            initial_allocation=init_alloc,
            initial_metrics=init_metrics,
            status_quo_allocation=sq_alloc,
            status_quo_metrics=sq_metrics,
            history=history,
            sa_config=self.sa_config,
            total_simulations_run=self.evaluator.total_simulations_run,
            unique_evaluations=self.evaluator.unique_evaluations,
            cache_hits=self.evaluator.cache_hits,
            elapsed_seconds=elapsed,
            metadata={
                "graph_mode": graph_mode,
                "weather_profile": self.evaluator.weather_profile,
                "patrol_profile": self.evaluator.patrol_profile,
                "train_seeds": list(self.evaluator.train_seeds),
                "budget": {
                    "max_active_bases": self.config.staffing.max_active_bases,
                    "professionals": self.config.staffing.professionals,
                    "volunteers": self.config.staffing.volunteers,
                    "quads": self.config.staffing.quads,
                },
            },
        )


__all__ = [
    "SimulatedAnnealingOptimizer",
    "SAConfig",
    "OptimizationResult",
    "StepRecord",
    "EvaluationMetrics",
    "AllocationObjectiveEvaluator",
    "FeasibleNeighborhoodExplorer",
    "AllocationDict",
    "AllocationKey",
    "FitnessFunction",
    "normalize_allocation_dict",
    "canonical_allocation_key",
    "apply_budget_overrides",
    "default_objective_fitness",
    "resolve_optimizer_routing",
]
