"""
Ewaluator funkcji celu J dla konfiguracji baz GOPR z metodą Common Random Numbers (CRN) i memoizacją.

Źródła metodologiczne:
- Law, A. M. (2015). Simulation Modeling and Analysis (5th ed.). McGraw-Hill — rozdz. 11–12
  (redukcja wariancji Common Random Numbers w porównywaniu wariantów systemu DES).
"""

from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np

from src.core.base import RescueBase, RescueBaseCatalog
from src.core.config import SimulationConfig
from src.metrics.simulation_runner import (
    BenchmarkDataset,
    SimulationResults,
    run_simulation_evaluation,
)
from src.optimization.models import (
    AllocationKey,
    EvaluationMetrics,
    FitnessFunction,
    canonical_allocation_key,
    normalize_allocation_dict,
)
from src.routing.gorce_trails_network import GorceTrailRoutingService
from src.routing.rescuer.terrain_routing import TerrainRoutingService
from src.routing.routing_interface import AbstractRoutingService


def default_objective_fitness(
    results: SimulationResults,
    config: SimulationConfig,
    fixed_cost_weight: float = 0.0,
) -> float:
    """
    Domyślna funkcja kosztu J zgodna z DefaultFitnessEvaluator w pakiecie experiments:
        J = Mean(T_resp) + w_critical * P95(T_crit) + unresolved_penalty * N_unres + w_cost * FixedCost
    """
    j_base = results.compute_fitness(
        w_critical=config.simulation.fitness_w_critical,
        budget_penalty=0.0,
        unresolved_penalty_per_incident=config.simulation.unresolved_penalty,
    )
    return round(float(j_base + fixed_cost_weight * results.total_fixed_cost), 4)


def resolve_optimizer_routing(
    config: SimulationConfig,
    catalog: RescueBaseCatalog,
    use_light_graph: bool = False,
    graph_pkl: Optional[Union[str, Path]] = None,
    routing_service: Optional[AbstractRoutingService] = None,
    graph: Optional[nx.DiGraph] = None,
) -> Tuple[AbstractRoutingService, Optional[nx.DiGraph]]:
    """
    Ładuje jednokrotnie serwis trasowania (pełny graf DEM .pkl lub lekki graf 12 węzłów)
    i przypina do niego wszystkie bazy kandydujące, utrzymując wspólny @lru_cache A*.
    """
    if routing_service is not None:
        r_graph = getattr(routing_service, "graph", None)
        if r_graph is not None:
            catalog.snap_all_to_graph(r_graph)
        effective_graph = graph if graph is not None else (
            r_graph if isinstance(routing_service, TerrainRoutingService) else None
        )
        return routing_service, effective_graph

    if not use_light_graph:
        pkl_path = Path(graph_pkl) if graph_pkl is not None else config.paths.terrain_graph_pkl_path
        if pkl_path.exists():
            routing = TerrainRoutingService(pkl_path, default_weather=config.get_weather())
            catalog.snap_all_to_graph(routing.graph)
            return routing, routing.graph

    routing = GorceTrailRoutingService(default_weather=config.get_weather())
    catalog.snap_all_to_graph(routing.graph)
    return routing, None


class AllocationObjectiveEvaluator:
    """
    Ewaluator konfiguracji baz GOPR z metodą Common Random Numbers (CRN) i memoizacją.

    Współdzieli pojedynczy `routing_service` (utrzymujący gorący @lru_cache tras A*) oraz stały
    zbiór `datasets` pomiędzy wszystkimi ocenianymi kandydatami, eliminując szum losowy
    pomiędzy sąsiednimi krokami optymalizatora (Law, 2015).
    """

    def __init__(
        self,
        config: SimulationConfig,
        catalog: RescueBaseCatalog,
        routing_service: AbstractRoutingService,
        sampler_graph: Optional[nx.DiGraph] = None,
        datasets: Optional[Sequence[BenchmarkDataset]] = None,
        train_replications: int = 4,
        num_incidents: Optional[int] = 40,
        train_base_seed: int = 1000,
        weather_profile: Optional[str] = None,
        patrol_profile: Optional[str] = None,
        fitness_fn: Optional[FitnessFunction] = None,
        fixed_cost_weight: float = 0.0,
        peak_mean_min: Optional[float] = None,
        off_peak_mean_min: Optional[float] = None,
    ):
        self.config = config
        self.catalog = catalog
        self.routing_service = routing_service
        self.sampler_graph = sampler_graph
        self.weather_profile = weather_profile or config.default_weather_profile
        self.patrol_profile = self._resolve_patrol_profile(config, patrol_profile)
        self.fixed_cost_weight = float(fixed_cost_weight)

        r_graph = getattr(self.routing_service, "graph", None)
        if r_graph is not None:
            self.catalog.snap_all_to_graph(r_graph)

        if fitness_fn is not None:
            self.fitness_fn: FitnessFunction = fitness_fn
        else:
            self.fitness_fn = lambda res, cfg: default_objective_fitness(
                res, cfg, fixed_cost_weight=self.fixed_cost_weight
            )

        resolved_incidents = (
            int(num_incidents)
            if num_incidents is not None
            else int(config.simulation.default_num_incidents)
        )
        self.train_seeds: List[int] = [int(train_base_seed) + i for i in range(int(train_replications))]

        if datasets is not None:
            self.datasets: List[BenchmarkDataset] = list(datasets)
            self.train_seeds = [
                int(ds.seed) if ds.seed is not None else (int(train_base_seed) + idx)
                for idx, ds in enumerate(self.datasets)
            ]
        else:
            shared_spatial_sampler = self.config.build_spatial_sampler(graph=self.sampler_graph)
            self.datasets = [
                BenchmarkDataset.generate(
                    num_incidents=resolved_incidents,
                    seed=seed,
                    peak_mean=peak_mean_min,
                    off_peak_mean=off_peak_mean_min,
                    config=self.config,
                    graph=self.sampler_graph,
                    spatial_sampler=shared_spatial_sampler,
                )
                for seed in self.train_seeds
            ]

        self._cache: Dict[AllocationKey, EvaluationMetrics] = {}
        self.total_simulations_run: int = 0
        self.unique_evaluations: int = 0
        self.cache_hits: int = 0

    @staticmethod
    def _resolve_patrol_profile(config: SimulationConfig, patrol_profile: Optional[str]) -> str:
        """
        Dobiera profil patroli: jeśli nie podano jawnie `patrol_profile`, a budżet zawiera quady (> 0)
        przy domyślnym profilu z `disable_quads=True`, przełącza na `gopr_standard_quads`.
        """
        if patrol_profile is not None:
            return patrol_profile
        default_key = config.default_patrol_profile
        if (
            config.staffing.quads > 0
            and config.get_patrol_policy(default_key).disable_quads
            and "gopr_standard_quads" in config.patrol_profiles
        ):
            return "gopr_standard_quads"
        return default_key

    def build_bases(
        self,
        allocation: Union[Sequence[RescueBase], Mapping[str, Mapping[str, int]]],
        validate_budget: bool = True,
    ) -> List[RescueBase]:
        """Buduje świeżą, zwalidowaną listę obiektów RescueBase ze słownika lub sekwencji."""
        alloc_dict = normalize_allocation_dict(allocation)
        max_active = self.config.staffing.max_active_bases if validate_budget else None
        bases = self.catalog.build_configuration(
            staffing_by_base=alloc_dict,
            max_active_bases=max_active,
            clamp=False,
        )
        if validate_budget:
            violations = self.config.validate_staffing_against_budget(bases)
            if violations:
                raise ValueError(
                    "Konfiguracja baz narusza budżet lub więzy lokalizacji: " + "; ".join(violations)
                )
        return bases

    def evaluate(
        self,
        allocation: Union[Sequence[RescueBase], Mapping[str, Mapping[str, int]]],
        validate_budget: bool = True,
        use_cache: bool = True,
    ) -> EvaluationMetrics:
        """
        Ocenia konfigurację baz na pakiecie treningowym CRN.
        Dla odwiedzonych wcześniej układów zwraca wynik z cache'u w czasie O(1).
        """
        alloc_dict = normalize_allocation_dict(allocation)
        key = canonical_allocation_key(alloc_dict)

        if use_cache and key in self._cache:
            self.cache_hits += 1
            return self._cache[key].with_cache_flag(True)

        template_bases = self.build_bases(alloc_dict, validate_budget=validate_budget)

        j_values: List[float] = []
        mean_times: List[float] = []
        p95_crits: List[float] = []
        unres_rates: List[float] = []
        fixed_costs: List[float] = []

        for dataset in self.datasets:
            fresh_bases = [replace(b) for b in template_bases]
            for b in fresh_bases:
                b.reset_runtime_resources()

            sim_res = run_simulation_evaluation(
                allocation=fresh_bases,
                benchmark_incidents=dataset,
                routing_service=self.routing_service,
                config=self.config,
                weather_profile=self.weather_profile,
                patrol_profile=self.patrol_profile,
                verbose=False,
            )
            self.total_simulations_run += 1

            j_val = float(self.fitness_fn(sim_res, self.config))
            j_values.append(j_val)
            mean_times.append(float(sim_res.mean_response_time))
            p95_crits.append(float(sim_res.p95_critical_response_time))
            unres_rate = 100.0 * float(sim_res.unresolved_count) / max(int(sim_res.total_incidents), 1)
            unres_rates.append(unres_rate)
            fixed_costs.append(float(sim_res.total_fixed_cost))

        std_j = float(np.std(j_values, ddof=1)) if len(j_values) >= 2 else 0.0
        metrics = EvaluationMetrics(
            mean_J=float(np.mean(j_values)),
            std_J=std_j,
            mean_response_time=float(np.mean(mean_times)),
            p95_critical_response_time=float(np.mean(p95_crits)),
            unresolved_rate=float(np.mean(unres_rates)),
            total_fixed_cost=float(np.mean(fixed_costs)),
            replication_Js=tuple(j_values),
            from_cache=False,
        )

        self.unique_evaluations += 1
        if use_cache:
            self._cache[key] = metrics
        return metrics
