"""
Modele danych, konfiguracja hiperparametrów (SAConfig) oraz struktury wyników optymalizacji baz GOPR.

Źródła metodologiczne:
- Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by Simulated Annealing.
  Science, 220(4598), 671–680.
"""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from src.core.base import RescueBase
from src.core.config import SimulationConfig
from src.metrics.simulation_runner import SimulationResults


AllocationDict = Dict[str, Dict[str, int]]
AllocationKey = Tuple[Tuple[str, int, int, int], ...]
FitnessFunction = Callable[[SimulationResults, SimulationConfig], float]


def normalize_allocation_dict(
    allocation: Union[Sequence[RescueBase], Mapping[str, Mapping[str, int]]],
) -> AllocationDict:
    """
    Sprowadza listę obiektów RescueBase lub słownik obsady do znormalizowanego słownika
    zawierającego wyłącznie aktywne bazy (posortowane po base_id).
    """
    normalized: AllocationDict = {}
    if isinstance(allocation, Mapping):
        items = sorted(allocation.items(), key=lambda kv: str(kv[0]))
        for bid, spec in items:
            pro = int(spec.get("professionals", 0))
            vol = int(spec.get("volunteers", 0))
            quads = int(spec.get("quads", 0))
            if pro + vol + quads > 0:
                normalized[str(bid)] = {
                    "professionals": pro,
                    "volunteers": vol,
                    "quads": quads,
                }
    else:
        for base in sorted(allocation, key=lambda b: b.base_id):
            pro = int(base.professionals)
            vol = int(base.volunteers)
            quads = int(base.quads)
            if pro + vol + quads > 0:
                normalized[base.base_id] = {
                    "professionals": pro,
                    "volunteers": vol,
                    "quads": quads,
                }
    return normalized


def canonical_allocation_key(
    allocation: Union[Sequence[RescueBase], Mapping[str, Mapping[str, int]]],
) -> AllocationKey:
    """Zwraca niemutowalny, hashowalny klucz konfiguracji baz na potrzeby cache'u ewaluacji."""
    norm = normalize_allocation_dict(allocation)
    return tuple(
        (bid, spec["professionals"], spec["volunteers"], spec["quads"])
        for bid, spec in sorted(norm.items(), key=lambda kv: kv[0])
    )


def apply_budget_overrides(
    config: SimulationConfig,
    max_active_bases: Optional[int] = None,
    professionals: Optional[int] = None,
    volunteers: Optional[int] = None,
    quads: Optional[int] = None,
) -> SimulationConfig:
    """Zwraca kopię SimulationConfig z nadpisanymi parametrami budżetu (jeśli podano)."""
    if (
        max_active_bases is None
        and professionals is None
        and volunteers is None
        and quads is None
    ):
        return config

    updated_staffing = replace(
        config.staffing,
        max_active_bases=(
            int(max_active_bases) if max_active_bases is not None else config.staffing.max_active_bases
        ),
        professionals=(
            int(professionals) if professionals is not None else config.staffing.professionals
        ),
        volunteers=(
            int(volunteers) if volunteers is not None else config.staffing.volunteers
        ),
        quads=(
            int(quads) if quads is not None else config.staffing.quads
        ),
    )
    return replace(config, staffing=updated_staffing)


@dataclass(frozen=True)
class SAConfig:
    """
    Niemutowalna konfiguracja hiperparametrów optymalizatora Symulowanego Wyżarzania (SA).

    Harmonogram chłodzenia geometrycznego (Kirkpatrick et al., 1983):
        T_{k} = T_0 * (T_end / T_0)^(k / iterations)
    """

    iterations: int = 120
    initial_temp: float = 15.0
    final_temp: float = 0.30
    train_replications: int = 4
    num_incidents: Optional[int] = 40
    train_base_seed: int = 1000
    optimizer_seed: int = 2026
    stagnation_limit: int = 25
    min_active_bases: int = 2
    max_active_bases: Optional[int] = None
    professionals_budget: Optional[int] = None
    volunteers_budget: Optional[int] = None
    quads_budget: Optional[int] = None
    weather_profile: Optional[str] = None
    patrol_profile: Optional[str] = None
    fixed_cost_weight: float = 0.0
    start_mode: str = "warm_random"  # "random" | "warm_random" | "status_quo"
    initial_random_candidates: int = 3
    prefer_pair_transfers: bool = True
    weight_transfer: float = 0.35
    weight_swap_roles: float = 0.20
    weight_relocate_base: float = 0.30
    weight_split_merge: float = 0.15
    peak_mean_min: Optional[float] = None
    off_peak_mean_min: Optional[float] = None

    def __post_init__(self) -> None:
        if self.iterations < 1:
            raise ValueError("iterations musi wynosić co najmniej 1.")
        if self.initial_temp <= 0.0 or self.final_temp <= 0.0:
            raise ValueError("Temperatury initial_temp oraz final_temp muszą być dodatnie.")
        if self.final_temp > self.initial_temp:
            raise ValueError("final_temp nie może być większa niż initial_temp.")
        if self.train_replications < 1:
            raise ValueError("train_replications musi wynosić co najmniej 1.")
        if self.num_incidents is not None and self.num_incidents < 1:
            raise ValueError("num_incidents musi wynosić co najmniej 1.")
        if self.min_active_bases < 1:
            raise ValueError("min_active_bases musi wynosić co najmniej 1.")
        if self.stagnation_limit < 0:
            raise ValueError("stagnation_limit nie może być ujemny.")
        if self.start_mode not in ("random", "warm_random", "status_quo"):
            raise ValueError(
                f"Nieznany start_mode={self.start_mode!r}. Dozwolone: 'random', 'warm_random', 'status_quo'."
            )
        if self.initial_random_candidates < 1:
            raise ValueError("initial_random_candidates musi wynosić co najmniej 1.")
        weights = (
            self.weight_transfer,
            self.weight_swap_roles,
            self.weight_relocate_base,
            self.weight_split_merge,
        )
        if any(w < 0.0 for w in weights) or sum(weights) <= 0.0:
            raise ValueError("Wagi operatorów sąsiedztwa muszą być nieujemne, a ich suma dodatnia.")

    def temperature_at(self, step: int) -> float:
        """Oblicza temperaturę w kroku `step` (0 <= step <= iterations) wg chłodzenia geometrycznego."""
        if self.iterations <= 1 or step <= 0:
            return float(self.initial_temp)
        progress = min(1.0, max(0.0, float(step) / float(self.iterations)))
        ratio = float(self.final_temp) / float(self.initial_temp)
        return float(self.initial_temp) * (ratio ** progress)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iterations": self.iterations,
            "initial_temp": self.initial_temp,
            "final_temp": self.final_temp,
            "train_replications": self.train_replications,
            "num_incidents": self.num_incidents,
            "train_base_seed": self.train_base_seed,
            "optimizer_seed": self.optimizer_seed,
            "stagnation_limit": self.stagnation_limit,
            "min_active_bases": self.min_active_bases,
            "max_active_bases": self.max_active_bases,
            "professionals_budget": self.professionals_budget,
            "volunteers_budget": self.volunteers_budget,
            "quads_budget": self.quads_budget,
            "weather_profile": self.weather_profile,
            "patrol_profile": self.patrol_profile,
            "fixed_cost_weight": self.fixed_cost_weight,
            "start_mode": self.start_mode,
            "initial_random_candidates": self.initial_random_candidates,
            "prefer_pair_transfers": self.prefer_pair_transfers,
            "operator_weights": {
                "transfer": self.weight_transfer,
                "swap_roles": self.weight_swap_roles,
                "relocate_base": self.weight_relocate_base,
                "split_merge": self.weight_split_merge,
            },
        }


@dataclass(frozen=True)
class EvaluationMetrics:
    """Zagregowane metryki funkcji celu uśrednione po M replikacjach treningowych CRN."""

    mean_J: float
    std_J: float
    mean_response_time: float
    p95_critical_response_time: float
    unresolved_rate: float
    total_fixed_cost: float
    replication_Js: Tuple[float, ...] = field(default_factory=tuple)
    from_cache: bool = False

    def with_cache_flag(self, from_cache: bool) -> "EvaluationMetrics":
        return replace(self, from_cache=from_cache)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean_J": round(self.mean_J, 4),
            "std_J": round(self.std_J, 4),
            "mean_response_time": round(self.mean_response_time, 4),
            "p95_critical_response_time": round(self.p95_critical_response_time, 4),
            "unresolved_rate": round(self.unresolved_rate, 4),
            "total_fixed_cost": round(self.total_fixed_cost, 4),
            "replication_Js": [round(v, 4) for v in self.replication_Js],
        }


@dataclass(frozen=True)
class StepRecord:
    """Zapis pojedynczej iteracji algorytmu Symulowanego Wyżarzania (do analizy i wykresu zbieżności)."""

    iteration: int
    operator: str
    temperature: float
    candidate_J: float
    current_J: float
    best_J: float
    accepted: bool
    is_new_best: bool
    from_cache: bool
    recentered_to_best: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "iteration": self.iteration,
            "operator": self.operator,
            "temperature": round(self.temperature, 4),
            "candidate_J": round(self.candidate_J, 4),
            "current_J": round(self.current_J, 4),
            "best_J": round(self.best_J, 4),
            "accepted": self.accepted,
            "is_new_best": self.is_new_best,
            "from_cache": self.from_cache,
            "recentered_to_best": self.recentered_to_best,
        }


@dataclass
class OptimizationResult:
    """
    Kompletny wynik uruchomienia optymalizatora baz GOPR.

    Metoda `to_dict()` / `save_json()` zapisuje klucz główny `"allocation"` bezpośrednio
    kompatybilny z `JsonAllocationProvider` w `experiments/framework.py`.
    """

    best_bases: List[RescueBase]
    best_allocation: AllocationDict
    best_metrics: EvaluationMetrics
    initial_allocation: AllocationDict
    initial_metrics: EvaluationMetrics
    status_quo_allocation: Optional[AllocationDict]
    status_quo_metrics: Optional[EvaluationMetrics]
    history: List[StepRecord]
    sa_config: SAConfig
    total_simulations_run: int
    unique_evaluations: int
    cache_hits: int
    elapsed_seconds: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def best_J(self) -> float:
        return float(self.best_metrics.mean_J)

    @property
    def status_quo_J(self) -> Optional[float]:
        return float(self.status_quo_metrics.mean_J) if self.status_quo_metrics is not None else None

    @property
    def improvement_vs_status_quo_pct(self) -> Optional[float]:
        sq = self.status_quo_J
        if sq is None or sq <= 0.0:
            return None
        return round(100.0 * (sq - self.best_J) / sq, 2)

    def to_dict(self, include_history: bool = True) -> Dict[str, Any]:
        meta: Dict[str, Any] = {
            "algorithm": "simulated_annealing",
            "best_J": round(self.best_J, 4),
            "initial_J": round(self.initial_metrics.mean_J, 4),
            "status_quo_J": round(self.status_quo_J, 4) if self.status_quo_J is not None else None,
            "improvement_vs_status_quo_pct": self.improvement_vs_status_quo_pct,
            "total_simulations_run": self.total_simulations_run,
            "unique_evaluations": self.unique_evaluations,
            "cache_hits": self.cache_hits,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "sa_config": self.sa_config.to_dict(),
            **self.metadata,
        }
        payload: Dict[str, Any] = {
            "metadata": meta,
            "allocation": self.best_allocation,
            "best_metrics": self.best_metrics.to_dict(),
            "initial_allocation": self.initial_allocation,
            "initial_metrics": self.initial_metrics.to_dict(),
            "status_quo_allocation": self.status_quo_allocation,
            "status_quo_metrics": (
                self.status_quo_metrics.to_dict() if self.status_quo_metrics is not None else None
            ),
        }
        if include_history:
            payload["history"] = [step.to_dict() for step in self.history]
        return payload

    def save_json(self, filepath: Union[str, Path], include_history: bool = True) -> Path:
        """Zapisuje najlepszą znalezioną alokację wraz z metadanymi i historią do pliku JSON."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(include_history=include_history), f, indent=2, ensure_ascii=False)
        return path
