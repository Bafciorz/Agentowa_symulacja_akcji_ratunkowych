"""
Modularny framework eksperymentów Monte Carlo dla symulatora GOPR (DES + ABM).

Kluczowe punkty rozszerzalności (Wzorzec Strategii / Dependency Injection):
1. `FitnessFunction` / `DefaultFitnessEvaluator`: wymienna funkcja celu J — zmiana definicji J
   w optymalizatorze wymaga podmiany jednego obiektu/funkcji (lub przeliczenia z surowych danych JSON).
2. `MetricSpec`: deklaratywny rejestr metryk zbieranych z każdego `SimulationResults`.
3. `AllocationProvider`: wymienne źródła konfiguracji baz (statyczne Status Quo, losowe w budżecie,
   wczytane z JSON wyniku optymalizatora, albo dowolny callback).
4. `ExperimentVariant` + `ExperimentScenario` + `MonteCarloRunner`: generyczny silnik
   Common Random Numbers (CRN) z estymacją 95% przedziałów ufności (rozkład t-Studenta).
"""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np
from scipy import stats

from src.core.base import RescueBase, RescueBaseCatalog
from src.core.config import SimulationConfig
from src.core.patrol import PatrolPolicy
from src.core.stochastic_interface import AbstractSpatialSampler
from src.metrics.simulation_runner import (
    BenchmarkDataset,
    SimulationResults,
    run_simulation_evaluation,
)
from src.routing.routing_interface import AbstractRoutingService
from src.routing.weather_conditions import WeatherConditions
from src.visualization.recorder import SimulationRecorder


FitnessFunction = Callable[[SimulationResults, SimulationConfig], float]
AllocationProvider = Callable[[int, np.random.Generator], List[RescueBase]]


# ==============================================================================
# 1. STRATEGIA FUNKCJI CELU J I REJESTR METRYK
# ==============================================================================

@dataclass(frozen=True)
class DefaultFitnessEvaluator:
    """
    Domyślna strategia obliczania funkcji celu J z wagami pobieranymi z SimulationConfig.
    Można łatwo sparametryzować (np. dodać wagę kosztu stałego baz `fixed_cost_weight`)
    lub całkowicie zastąpić dowolną funkcją `(SimulationResults, SimulationConfig) -> float`.
    """

    w_critical: Optional[float] = None
    unresolved_penalty_per_incident: Optional[float] = None
    fixed_cost_weight: float = 0.0

    def __call__(self, results: SimulationResults, config: SimulationConfig) -> float:
        w_crit = config.simulation.fitness_w_critical if self.w_critical is None else self.w_critical
        unres_pen = (
            config.simulation.unresolved_penalty
            if self.unresolved_penalty_per_incident is None
            else self.unresolved_penalty_per_incident
        )
        j_base = results.compute_fitness(
            w_critical=w_crit,
            budget_penalty=0.0,
            unresolved_penalty_per_incident=unres_pen,
        )
        return round(float(j_base + self.fixed_cost_weight * results.total_fixed_cost), 4)


@dataclass(frozen=True)
class MetricSpec:
    """Deklaratywna definicja pojedynczej metryki zbieranej z pojedynczej replikacji."""

    key: str
    label: str
    unit: str
    extractor: Callable[[SimulationResults, SimulationConfig], float]
    lower_is_better: bool = True


def build_default_metrics(
    fitness_fn: Optional[FitnessFunction] = None,
) -> List[MetricSpec]:
    """Buduje standardowy rejestr metryk używany przez MonteCarloRunner i raportowanie."""
    active_fitness = fitness_fn if fitness_fn is not None else DefaultFitnessEvaluator()
    return [
        MetricSpec(
            key="mean_response_time",
            label="Średni czas reakcji",
            unit="min",
            extractor=lambda res, _cfg: float(res.mean_response_time),
        ),
        MetricSpec(
            key="median_response_time",
            label="Mediana czasu reakcji",
            unit="min",
            extractor=lambda res, _cfg: float(res.median_response_time),
        ),
        MetricSpec(
            key="p95_response_time",
            label="P95 czasu reakcji",
            unit="min",
            extractor=lambda res, _cfg: float(res.p95_response_time),
        ),
        MetricSpec(
            key="p95_critical_response_time",
            label="P95 CRITICAL",
            unit="min",
            extractor=lambda res, _cfg: float(res.p95_critical_response_time),
        ),
        MetricSpec(
            key="unresolved_count",
            label="Nieobsłużone wezwania",
            unit="szt.",
            extractor=lambda res, _cfg: float(res.unresolved_count),
        ),
        MetricSpec(
            key="unresolved_rate",
            label="Odsetek nieobsłużonych",
            unit="%",
            extractor=lambda res, _cfg: round(
                100.0 * float(res.unresolved_count) / max(int(res.total_incidents), 1), 4
            ),
        ),
        MetricSpec(
            key="total_fixed_cost",
            label="Koszt stały baz",
            unit="pkt",
            extractor=lambda res, _cfg: float(res.total_fixed_cost),
        ),
        MetricSpec(
            key="search_found_rate",
            label="Skuteczność poszukiwań",
            unit="%",
            extractor=lambda res, _cfg: round(
                100.0 * float(res.search_found_count) / float(res.search_total_count), 4
            )
            if res.search_total_count > 0
            else 100.0,
            lower_is_better=False,
        ),
        MetricSpec(
            key="mean_search_response_time",
            label="Średni czas odnalezienia SEARCH",
            unit="min",
            extractor=lambda res, _cfg: float(res.mean_search_response_time),
        ),
        MetricSpec(
            key="mean_search_duration",
            label="Średni czas przeszukiwania od LKP",
            unit="min",
            extractor=lambda res, _cfg: float(res.mean_search_duration),
        ),
        MetricSpec(
            key="evacuated_count",
            label="Ukończone ewakuacje PRM",
            unit="szt.",
            extractor=lambda res, _cfg: float(res.evacuated_count),
            lower_is_better=False,
        ),
        MetricSpec(
            key="mean_evacuation_time",
            label="Średni czas do przekazania PRM",
            unit="min",
            extractor=lambda res, _cfg: float(res.mean_evacuation_time),
        ),
        MetricSpec(
            key="fitness_J",
            label="Funkcja celu J",
            unit="pkt",
            extractor=lambda res, cfg: float(active_fitness(res, cfg)),
        ),
    ]


# ==============================================================================
# 2. DOSTAWCY KONFIGURACJI BAZ (ALLOCATION PROVIDERS)
# ==============================================================================

class StaticAllocationProvider:
    """Zwraca świeże kopie stałej listy baz (np. układu odniesienia Status Quo GOPR)."""

    def __init__(self, bases: Sequence[RescueBase]):
        self._bases: Tuple[RescueBase, ...] = tuple(replace(b) for b in bases)

    def __call__(self, replication_idx: int, rng: np.random.Generator) -> List[RescueBase]:
        return [replace(b) for b in self._bases]


class RandomBudgetAllocationProvider:
    """
    Losuje w pełni dopuszczalną konfigurację baz z katalogu kandydatów w granicach
    budżetu z SimulationConfig (max_active_bases, professionals, volunteers, quads)
    z poszanowaniem ograniczeń fizycznych lokalizacji (allow_volunteers, allow_quads, max_staff, max_quads).
    """

    def __init__(
        self,
        catalog: RescueBaseCatalog,
        config: SimulationConfig,
        min_active_bases: int = 2,
        max_attempts: int = 250,
    ):
        self.catalog = catalog
        self.config = config
        self.min_active_bases = max(1, int(min_active_bases))
        self.max_attempts = max(10, int(max_attempts))

    def _min_viable_base_staff(self) -> int:
        policy = self.config.get_patrol_policy()
        if policy.allow_solo_departure:
            return 1
        return max(1, int(policy.min_patrol_size))

    def _subset_can_fit_budget(self, subset: Sequence[RescueBase]) -> bool:
        budget = self.config.staffing
        total_staff = budget.professionals + budget.volunteers
        total_staff_cap = sum(b.max_staff for b in subset)
        if total_staff_cap < total_staff:
            return False

        vol_cap = sum(b.max_staff for b in subset if b.allow_volunteers)
        if vol_cap < budget.volunteers:
            return False

        quad_cap = sum(b.max_quads for b in subset if b.allow_quads)
        if quad_cap < budget.quads:
            return False

        min_staff = self._min_viable_base_staff()
        if min_staff >= 2 and total_staff >= min_staff:
            if any(b.max_staff < min_staff for b in subset):
                return False
            if len(subset) * min_staff > total_staff:
                return False
            pro_only_count = sum(1 for b in subset if not b.allow_volunteers)
            if pro_only_count * min_staff > budget.professionals:
                return False

        return True

    def __call__(self, replication_idx: int, rng: np.random.Generator) -> List[RescueBase]:
        all_candidates = self.catalog.all_candidates()
        if not all_candidates:
            raise ValueError("Katalog baz kandydujących jest pusty.")

        budget = self.config.staffing
        total_staff = budget.professionals + budget.volunteers
        min_staff = self._min_viable_base_staff()
        enforce_min_staff = min_staff >= 2 and total_staff >= min_staff

        max_k = min(budget.max_active_bases, len(all_candidates))
        if enforce_min_staff:
            max_k = min(max_k, total_staff // min_staff)
        min_k = min(self.min_active_bases, max_k)

        chosen_templates: Optional[List[RescueBase]] = None
        for _ in range(self.max_attempts):
            k = int(rng.integers(min_k, max_k + 1))
            idxs = rng.choice(len(all_candidates), size=k, replace=False)
            subset = [all_candidates[int(i)] for i in idxs]
            if self._subset_can_fit_budget(subset):
                chosen_templates = subset
                break

        if chosen_templates is None:
            # Deterministyczny fallback: wybierz bazy o największej pojemności z dozwolonymi ochotnikami/quadami
            sorted_cands = sorted(
                all_candidates,
                key=lambda b: (int(b.allow_volunteers), b.max_staff, b.max_quads),
                reverse=True,
            )
            chosen_templates = sorted_cands[:max_k]
            if not self._subset_can_fit_budget(chosen_templates):
                raise ValueError(
                    "Żaden podzbiór baz w katalogu nie mieści zadanego budżetu kadrowo-sprzętowego."
                )

        # Budujemy kopie z wyzerowaną obsadą i rozdzielamy zasoby losowo, zaczynając od najbardziej ograniczonych
        bases = [
            b.with_staffing(professionals=0, volunteers=0, quads=0)
            for b in chosen_templates
        ]

        rem_vol = int(budget.volunteers)
        rem_pro = int(budget.professionals)

        # 0. Przy zakazie wyjść solo gwarantujemy każdej wybranej bazie minimum min_staff (bez martwych baz 1-os.)
        if enforce_min_staff:
            for b in bases:
                if not b.allow_volunteers:
                    need = min(min_staff - b.total_staff, rem_pro)
                    b.professionals += need
                    rem_pro -= need
            vol_bases = [b for b in bases if b.allow_volunteers]
            for b in vol_bases:
                while b.total_staff < min_staff and rem_vol > 0:
                    b.volunteers += 1
                    rem_vol -= 1
                while b.total_staff < min_staff and rem_pro > 0:
                    b.professionals += 1
                    rem_pro -= 1

        # 1. Pozostali ochotnicy (tylko do baz z allow_volunteers=True i wolnym miejscem w max_staff)
        for _ in range(rem_vol):
            eligible = [b for b in bases if b.allow_volunteers and b.total_staff < b.max_staff]
            if not eligible:
                break
            target = eligible[int(rng.integers(0, len(eligible)))]
            target.volunteers += 1

        # 2. Pozostali zawodowi (do dowolnej wybranej bazy z wolnym miejscem w max_staff)
        for _ in range(rem_pro):
            eligible = [b for b in bases if b.total_staff < b.max_staff]
            if not eligible:
                break
            target = eligible[int(rng.integers(0, len(eligible)))]
            target.professionals += 1

        # 3. Quady (tylko do baz z allow_quads=True i wolnym miejscem w max_quads)
        for _ in range(budget.quads):
            eligible = [b for b in bases if b.allow_quads and b.quads < b.max_quads]
            if not eligible:
                break
            target = eligible[int(rng.integers(0, len(eligible)))]
            target.quads += 1

        active = [b for b in bases if b.is_active]
        for b in active:
            b.reset_runtime_resources()

        violations = self.config.validate_staffing_against_budget(active)
        if violations:
            raise ValueError(
                "Wygenerowana losowa konfiguracja narusza ograniczenia budżetu: " + "; ".join(violations)
            )
        return active


class JsonAllocationProvider:
    """
    Wczytuje gotową konfigurację baz (np. wynik optymalizatora Tomka) z pliku JSON.

    Obsługuje 3 równoważne formaty JSON:
    1. Płaski słownik: `{"Schronisko_Turbacz": {"professionals": 4, "volunteers": 0, "quads": 0}, ...}`
    2. Słownik z metadanymi: `{"allocation": {...}, "metadata": {...}}` (lub klucz `"best_allocation"` / `"bases"`)
    3. Lista obiektów baz: `[{"base_id": "Schronisko_Turbacz", "professionals": 4, ...}, ...]`
    """

    def __init__(
        self,
        filepath: Union[str, Path],
        catalog: RescueBaseCatalog,
        config: Optional[SimulationConfig] = None,
        validate_budget: bool = True,
        clamp: bool = False,
    ):
        self.filepath = Path(filepath)
        self.bases: List[RescueBase] = self._load_bases(
            filepath=self.filepath,
            catalog=catalog,
            config=config,
            validate_budget=validate_budget,
            clamp=clamp,
        )

    @staticmethod
    def _extract_staffing_map(payload: Any) -> Dict[str, Dict[str, int]]:
        if isinstance(payload, dict):
            for key in ("allocation", "best_allocation", "bases"):
                if key in payload:
                    payload = payload[key]
                    break

        if isinstance(payload, list):
            staffing_map: Dict[str, Dict[str, int]] = {}
            for item in payload:
                if not isinstance(item, dict) or "base_id" not in item:
                    raise ValueError(f"Element listy baz w JSON musi zawierać 'base_id': {item!r}")
                bid = str(item["base_id"])
                staffing_map[bid] = {
                    "professionals": int(item.get("professionals", 0)),
                    "volunteers": int(item.get("volunteers", 0)),
                    "quads": int(item.get("quads", 0)),
                }
            return staffing_map

        if isinstance(payload, dict):
            staffing_map = {}
            for bid, spec in payload.items():
                if not isinstance(spec, dict):
                    raise ValueError(f"Niepoprawny wpis obsady dla bazy '{bid}': {spec!r}")
                staffing_map[str(bid)] = {
                    "professionals": int(spec.get("professionals", 0)),
                    "volunteers": int(spec.get("volunteers", 0)),
                    "quads": int(spec.get("quads", 0)),
                }
            return staffing_map

        raise ValueError(f"Nieobsługiwany format JSON konfiguracji baz: {type(payload)}")

    @classmethod
    def _load_bases(
        cls,
        filepath: Path,
        catalog: RescueBaseCatalog,
        config: Optional[SimulationConfig],
        validate_budget: bool,
        clamp: bool,
    ) -> List[RescueBase]:
        with open(filepath, "r", encoding="utf-8") as f:
            raw = json.load(f)

        staffing_map = cls._extract_staffing_map(raw)
        max_active = config.staffing.max_active_bases if config is not None else None
        bases = catalog.build_configuration(
            staffing_by_base=staffing_map,
            max_active_bases=max_active if validate_budget else None,
            clamp=clamp,
        )

        if validate_budget and config is not None:
            violations = config.validate_staffing_against_budget(bases)
            if violations:
                raise ValueError(
                    f"Konfiguracja w pliku '{filepath}' narusza budżet/ograniczenia: "
                    + "; ".join(violations)
                )
        return bases

    def __call__(self, replication_idx: int, rng: np.random.Generator) -> List[RescueBase]:
        return [replace(b) for b in self.bases]


# ==============================================================================
# 3. OPIS SCENARIUSZY I WYNIKI STATYSTYCZNE
# ==============================================================================

@dataclass
class ExperimentVariant:
    """Pojedynczy wariant porównywany w ramach scenariusza eksperymentalnego."""

    name: str
    allocation_provider: AllocationProvider
    weather_profile: Optional[str] = None
    weather: Optional[WeatherConditions] = None
    patrol_profile: Optional[str] = None
    patrol_policy: Optional[PatrolPolicy] = None
    description: str = ""


@dataclass
class ExperimentScenario:
    """Kompletny opis jednego eksperymentu porównawczego (np. Bazy, BHP, Pogoda)."""

    scenario_id: str
    title: str
    variants: List[ExperimentVariant]
    description: str = ""
    plot_filename: Optional[str] = None
    plot_metrics: Tuple[str, ...] = (
        "mean_response_time",
        "p95_critical_response_time",
        "fitness_J",
    )


@dataclass(frozen=True)
class MetricStats:
    """Statystyki opisowe i 95% przedział ufności (Student-t) dla jednej metryki."""

    n: int
    mean: float
    std: float
    ci95_half_width: float
    ci95_low: float
    ci95_high: float
    median: float
    min_val: float
    max_val: float
    values: Tuple[float, ...] = field(default_factory=tuple)

    def to_dict(self, include_values: bool = True) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "n": self.n,
            "mean": round(self.mean, 4),
            "std": round(self.std, 4),
            "ci95_half_width": round(self.ci95_half_width, 4),
            "ci95_low": round(self.ci95_low, 4),
            "ci95_high": round(self.ci95_high, 4),
            "median": round(self.median, 4),
            "min": round(self.min_val, 4),
            "max": round(self.max_val, 4),
        }
        if include_values:
            payload["values"] = [round(v, 4) for v in self.values]
        return payload


def compute_metric_stats(values: Sequence[float], confidence: float = 0.95) -> MetricStats:
    """Oblicza średnią, odchylenie standardowe i dokładny przedział ufności t-Studenta."""
    arr = np.asarray(list(values), dtype=float)
    n = int(arr.size)
    if n == 0:
        return MetricStats(
            n=0,
            mean=0.0,
            std=0.0,
            ci95_half_width=0.0,
            ci95_low=0.0,
            ci95_high=0.0,
            median=0.0,
            min_val=0.0,
            max_val=0.0,
            values=(),
        )

    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))

    if n >= 2:
        std_val = float(np.std(arr, ddof=1))
        t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
        half_w = t_crit * (std_val / float(np.sqrt(n)))
    else:
        std_val = 0.0
        half_w = 0.0

    return MetricStats(
        n=n,
        mean=mean_val,
        std=std_val,
        ci95_half_width=half_w,
        ci95_low=mean_val - half_w,
        ci95_high=mean_val + half_w,
        median=median_val,
        min_val=min_val,
        max_val=max_val,
        values=tuple(float(v) for v in arr),
    )


@dataclass
class VariantSummary:
    """Zagregowane wyniki jednego wariantu z zachowaniem surowych replikacji."""

    variant_name: str
    description: str
    metrics: Dict[str, MetricStats]
    raw_replications: List[Dict[str, float]] = field(default_factory=list)

    def to_dict(self, include_raw: bool = True) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "variant_name": self.variant_name,
            "description": self.description,
            "metrics": {
                k: m.to_dict(include_values=False) for k, m in self.metrics.items()
            },
        }
        if include_raw:
            payload["raw_replications"] = self.raw_replications
        return payload


@dataclass
class ExperimentResult:
    """Pełny wynik pojedynczego scenariusza eksperymentalnego."""

    scenario_id: str
    title: str
    description: str
    replications: int
    num_incidents: int
    seeds: List[int]
    metric_specs: Dict[str, Tuple[str, str]]  # key -> (label, unit)
    variants: List[VariantSummary]
    plot_filename: Optional[str] = None
    plot_metrics: Tuple[str, ...] = (
        "mean_response_time",
        "p95_critical_response_time",
        "fitness_J",
    )
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_variant(self, name: str) -> VariantSummary:
        for v in self.variants:
            if v.variant_name == name:
                return v
        raise KeyError(f"Brak wariantu '{name}' w wyniku eksperymentu '{self.scenario_id}'.")

    def to_dict(self, include_raw: bool = True) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "title": self.title,
            "description": self.description,
            "replications": self.replications,
            "num_incidents": self.num_incidents,
            "seeds": list(self.seeds),
            "metric_specs": {
                k: {"label": lbl, "unit": unit} for k, (lbl, unit) in self.metric_specs.items()
            },
            "metadata": dict(self.metadata),
            "variants": [v.to_dict(include_raw=include_raw) for v in self.variants],
        }


def recompute_fitness_from_raw(
    result: ExperimentResult,
    raw_fitness_fn: Callable[[Dict[str, float]], float],
    metric_key: str = "fitness_J",
    label: str = "Funkcja celu J",
    unit: str = "pkt",
) -> ExperimentResult:
    """
    Przelicza funkcję celu J na podstawie zapisanych surowych metryk każdej replikacji
    BEZ ponownego uruchamiania symulacji SimPy.
    Pozwala błyskawicznie przetestować nową definicję J (np. po zmianie wag u Tomka).
    """
    updated_variants: List[VariantSummary] = []
    for var in result.variants:
        new_raw = []
        new_vals: List[float] = []
        for row in var.raw_replications:
            row_copy = dict(row)
            val = float(raw_fitness_fn(row_copy))
            row_copy[metric_key] = val
            new_raw.append(row_copy)
            new_vals.append(val)

        new_metrics = dict(var.metrics)
        new_metrics[metric_key] = compute_metric_stats(new_vals)
        updated_variants.append(
            VariantSummary(
                variant_name=var.variant_name,
                description=var.description,
                metrics=new_metrics,
                raw_replications=new_raw,
            )
        )

    new_specs = dict(result.metric_specs)
    new_specs[metric_key] = (label, unit)
    return ExperimentResult(
        scenario_id=result.scenario_id,
        title=result.title,
        description=result.description,
        replications=result.replications,
        num_incidents=result.num_incidents,
        seeds=list(result.seeds),
        metric_specs=new_specs,
        variants=updated_variants,
        plot_filename=result.plot_filename,
        plot_metrics=result.plot_metrics,
        metadata=dict(result.metadata),
    )


# ==============================================================================
# 4. SILNIK MONTE CARLO (COMMON RANDOM NUMBERS)
# ==============================================================================

def _format_duration_short(seconds: float) -> str:
    """Formatuje czas w sekundach do zwięzłego zapisu (np. '14.2s', '04m 18s', '1h 12m 05s')."""
    secs = max(0.0, float(seconds))
    if secs < 60.0:
        return f"{secs:4.1f}s"
    total_int = int(round(secs))
    hours, rem = divmod(total_int, 3600)
    mins, s = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m {s:02d}s"
    return f"{mins:02d}m {s:02d}s"


class MonteCarloRunner:
    """
    Generyczny silnik kampanii eksperymentalnych Monte Carlo (CRN).
    Działa z dowolną funkcją celu (`fitness_fn`), dowolnym rejestrem metryk (`metrics`)
    oraz jednym wspólnym `routing_service` (utrzymującym gorący `@lru_cache` A*).
    """

    def __init__(
        self,
        config: SimulationConfig,
        routing_service: Optional[AbstractRoutingService] = None,
        graph: Optional[nx.DiGraph] = None,
        fitness_fn: Optional[FitnessFunction] = None,
        metrics: Optional[Sequence[MetricSpec]] = None,
        spatial_sampler: Optional[AbstractSpatialSampler] = None,
        verbose: bool = False,
        show_progress: bool = True,
    ):
        self.config = config
        self.routing_service = routing_service
        self.graph = graph
        self.fitness_fn: FitnessFunction = fitness_fn if fitness_fn is not None else DefaultFitnessEvaluator()
        self.metrics: List[MetricSpec] = (
            list(metrics) if metrics is not None else build_default_metrics(self.fitness_fn)
        )
        self._spatial_sampler: Optional[AbstractSpatialSampler] = spatial_sampler
        self.verbose = bool(verbose)
        self.show_progress = bool(show_progress)

    def get_spatial_sampler(self) -> AbstractSpatialSampler:
        """
        Zwraca współdzielony sampler przestrzenny (np. TerrainSpatialSampler na dużym grafie .pkl).
        Budowany jednorazowo i reużywany we wszystkich replikacjach oraz scenariuszach,
        co eliminuje wielokrotne indeksowanie spójnej składowej i drzewa cKDTree.
        """
        if self._spatial_sampler is None:
            self._spatial_sampler = self.config.build_spatial_sampler(graph=self.graph)
        return self._spatial_sampler

    def run_scenario(
        self,
        scenario: ExperimentScenario,
        replications: int = 30,
        num_incidents: Optional[int] = None,
        base_seed: Optional[int] = None,
        peak_mean: Optional[float] = None,
        off_peak_mean: Optional[float] = None,
        save_sample_replays_dir: Optional[Union[str, Path]] = None,
        candidate_bases: Optional[Sequence[RescueBase]] = None,
    ) -> ExperimentResult:
        """
        Wykonuje `replications` niezależnych replikacji z metodą Common Random Numbers (CRN):
        dla każdego seeda generuje jeden zbiór wypadków i testuje na nim wszystkie warianty.
        """
        if replications < 1:
            raise ValueError("Liczba replikacji musi wynosić co najmniej 1.")
        if not scenario.variants:
            raise ValueError(f"Scenariusz '{scenario.scenario_id}' nie zawiera żadnych wariantów.")

        t_scenario_start = time.perf_counter()
        resolved_num_incidents = (
            int(num_incidents) if num_incidents is not None else self.config.simulation.default_num_incidents
        )
        resolved_base_seed = int(base_seed) if base_seed is not None else self.config.simulation.default_seed
        seeds = [resolved_base_seed + i for i in range(replications)]
        total_variants = len(scenario.variants)
        total_sims = total_variants * replications
        graph_mode = "terrain_dem_pkl" if self.graph is not None else "gorce_trails_12_nodes"

        if self.show_progress:
            print(
                f"\n[START] {scenario.title} "
                f"({total_variants} warianty x {replications} replikacji = {total_sims} symulacji, "
                f"{resolved_num_incidents} wypadków/rep, tryb={graph_mode})",
                flush=True,
            )

        # 1. Generowanie wspólnych zbiorów wypadków (CRN) dla wszystkich wariantów
        t_crn_start = time.perf_counter()
        shared_spatial_sampler = self.get_spatial_sampler()
        datasets: List[BenchmarkDataset] = [
            BenchmarkDataset.generate(
                num_incidents=resolved_num_incidents,
                seed=seed,
                peak_mean=peak_mean,
                off_peak_mean=off_peak_mean,
                config=self.config,
                graph=self.graph,
                spatial_sampler=shared_spatial_sampler,
            )
            for seed in seeds
        ]
        if self.show_progress:
            seed_span = f"{seeds[0]}..{seeds[-1]}" if len(seeds) > 1 else str(seeds[0])
            print(
                f"  [CRN] Wygenerowano {replications} wspólnych zbiorów wypadków "
                f"(seed={seed_span}) w {time.perf_counter() - t_crn_start:.2f}s.",
                flush=True,
            )

        # 2. Ewaluacja każdego wariantu na tych samych zbiorach
        variant_summaries: List[VariantSummary] = []
        sims_completed = 0
        t_sims_start = time.perf_counter()

        for v_idx, variant in enumerate(scenario.variants):
            raw_rows: List[Dict[str, float]] = []
            series_by_key: Dict[str, List[float]] = {m.key: [] for m in self.metrics}
            t_var_start = time.perf_counter()

            if self.show_progress:
                print(
                    f"  -> [Wariant {v_idx + 1}/{total_variants}] {variant.name}",
                    flush=True,
                )

            for rep_idx, (seed, dataset) in enumerate(zip(seeds, datasets)):
                t_rep_start = time.perf_counter()
                alloc_rng = np.random.default_rng(seed * 1009 + v_idx * 37 + rep_idx)
                bases = variant.allocation_provider(rep_idx, alloc_rng)

                rep_recorder: Optional[SimulationRecorder] = None
                if save_sample_replays_dir is not None and rep_idx == 0:
                    rep_recorder = SimulationRecorder(
                        scenario_name=f"{scenario.title} — {variant.name} (rep 1, seed={seed})",
                        graph=self.graph if self.graph is not None else getattr(self.routing_service, "graph", None),
                    )

                sim_res = run_simulation_evaluation(
                    allocation=bases,
                    benchmark_incidents=dataset,
                    weather=variant.weather,
                    routing_service=self.routing_service,
                    patrol_policy=variant.patrol_policy,
                    config=self.config,
                    weather_profile=variant.weather_profile,
                    patrol_profile=variant.patrol_profile,
                    verbose=self.verbose,
                    recorder=rep_recorder,
                    scenario_name=(
                        rep_recorder.scenario_name if rep_recorder is not None else None
                    ),
                    candidate_bases=candidate_bases,
                )

                if rep_recorder is not None and save_sample_replays_dir is not None:
                    safe_var = re.sub(r"[^a-zA-Z0-9_-]+", "_", variant.name.strip()).strip("_")
                    replay_file = (
                        Path(save_sample_replays_dir)
                        / f"{scenario.scenario_id}__{safe_var}__seed{seed}.replay.json"
                    )
                    saved_rp = rep_recorder.save_to_json(replay_file, compact=True)
                    if self.show_progress:
                        print(f"     [REPLAY] Zapisano próbkę 3D: {saved_rp}", flush=True)

                row: Dict[str, float] = {"replication": float(rep_idx), "seed": float(seed)}
                for spec in self.metrics:
                    val = float(spec.extractor(sim_res, self.config))
                    row[spec.key] = val
                    series_by_key[spec.key].append(val)
                raw_rows.append(row)

                sims_completed += 1
                if self.show_progress:
                    dt_rep = time.perf_counter() - t_rep_start
                    elapsed_sims = time.perf_counter() - t_sims_start
                    avg_sim = elapsed_sims / max(sims_completed, 1)
                    eta_sec = avg_sim * max(0, total_sims - sims_completed)
                    pct = 100.0 * sims_completed / max(total_sims, 1)

                    j_now = row.get("fitness_J", float(self.fitness_fn(sim_res, self.config)))
                    j_series = series_by_key.get("fitness_J")
                    j_running = float(np.mean(j_series)) if j_series else j_now
                    unres_pct = 100.0 * float(sim_res.unresolved_count) / max(int(sim_res.total_incidents), 1)

                    print(
                        f"     [{sims_completed:3d}/{total_sims:3d} | {pct:5.1f}%] "
                        f"rep {rep_idx + 1:2d}/{replications} (seed={seed}) | "
                        f"J={j_now:8.2f} (śr. {j_running:8.2f}) | "
                        f"Mean={sim_res.mean_response_time:6.1f}m | Unres={unres_pct:5.1f}% | "
                        f"czas={dt_rep:5.2f}s | ETA={_format_duration_short(eta_sec)}",
                        flush=True,
                    )

            if self.show_progress:
                j_var_mean = (
                    float(np.mean(series_by_key["fitness_J"]))
                    if "fitness_J" in series_by_key and series_by_key["fitness_J"]
                    else 0.0
                )
                print(
                    f"     [Koniec wariantu {v_idx + 1}/{total_variants}] {variant.name} — "
                    f"śr. J={j_var_mean:.2f}, czas wariantu={_format_duration_short(time.perf_counter() - t_var_start)}",
                    flush=True,
                )

            aggregated = {
                spec.key: compute_metric_stats(series_by_key[spec.key])
                for spec in self.metrics
            }
            variant_summaries.append(
                VariantSummary(
                    variant_name=variant.name,
                    description=variant.description,
                    metrics=aggregated,
                    raw_replications=raw_rows,
                )
            )

        if self.show_progress:
            print(
                f"[GOTOWE] {scenario.title} ukończono w {_format_duration_short(time.perf_counter() - t_scenario_start)}.",
                flush=True,
            )

        return ExperimentResult(
            scenario_id=scenario.scenario_id,
            title=scenario.title,
            description=scenario.description,
            replications=replications,
            num_incidents=resolved_num_incidents,
            seeds=seeds,
            metric_specs={m.key: (m.label, m.unit) for m in self.metrics},
            variants=variant_summaries,
            plot_filename=scenario.plot_filename,
            plot_metrics=scenario.plot_metrics,
            metadata={
                "graph_mode": graph_mode,
                "base_seed": resolved_base_seed,
            },
        )
